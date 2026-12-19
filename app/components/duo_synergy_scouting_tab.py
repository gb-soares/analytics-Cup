"""Duo Synergy (Handler × Screener Archetypes) & Defensive Scouting with Empirical Bayes Shrinkage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import ALIASES_CSV

HANDLER_SCORER = "Scoring Guard"
HANDLER_PASSER = "Playmaker / Passer"
SCREENER_POPPER = "Popper / Spacer"
SCREENER_ROLLER = "Interior Roller"


@st.cache_data(show_spinner=False)
def _load_alias_map() -> dict[int, int]:
    if not ALIASES_CSV.exists():
        return {}
    al = pd.read_csv(ALIASES_CSV)
    return dict(zip(al["player_id"].astype(int), al["canonical_player_id"].astype(int)))


@st.cache_data(show_spinner=False)
def classify_player_archetypes(season_players: pd.DataFrame) -> pd.DataFrame:
    """Classify season players into Handler and Screener archetypes."""
    df = season_players.copy()
    df["rim_attempt_rate"] = df["rim_attempts"].fillna(0.0) / df["attempts"].replace(0, np.nan)

    h_active = df[df["handler_picks_per_game"].fillna(0) >= 0.5]
    h_shot_med = float(h_active["handler_shot_taken_pct"].median()) if not h_active.empty else 0.30
    h_ast_med = float(h_active["handler_assist_rate"].median()) if not h_active.empty else 0.15

    s_active = df[df["screener_picks_per_game"].fillna(0) >= 0.5]
    s_3pa_med = float(s_active["three_pa_rate"].median()) if not s_active.empty else 0.25
    s_rim_med = float(s_active["rim_attempt_rate"].median()) if not s_active.empty else 0.40

    ast = df.get("handler_assist_rate", pd.Series(0.0, index=df.index)).fillna(0.0)
    sht = df.get("handler_shot_taken_pct", pd.Series(0.0, index=df.index)).fillna(0.0)
    df["handler_archetype"] = np.where((ast - h_ast_med) > (sht - h_shot_med), HANDLER_PASSER, HANDLER_SCORER)

    tpa = df.get("three_pa_rate", pd.Series(0.0, index=df.index)).fillna(0.0)
    rim = df["rim_attempt_rate"].fillna(0.0)
    sc3 = df.get("screener_score_3pt", pd.Series(0.0, index=df.index)).fillna(0.0)
    sc2 = df.get("screener_score_2pt", pd.Series(0.0, index=df.index)).fillna(0.0)
    is_pop = ((tpa - s_3pa_med) >= (rim - s_rim_med)) | ((sc3 > sc2) & (tpa >= 0.25))
    df["screener_archetype"] = np.where(is_pop, SCREENER_POPPER, SCREENER_ROLLER)

    return df[["canonical_player_id", "player_name", "team_name", "handler_archetype", "screener_archetype"]]


@st.cache_data(show_spinner=False)
def prepare_duo_synergy_tables(
    df_delayed: pd.DataFrame,
    season_players: pd.DataFrame,
    rosters: pd.DataFrame,
    eb_prior_k: float = 15.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build Archetype × Archetype matrix and EB-shrunk nominative Duo table (half-court)."""
    arch_df = classify_player_archetypes(season_players)
    h_arch_map = arch_df.set_index("canonical_player_id")["handler_archetype"].to_dict()
    s_arch_map = arch_df.set_index("canonical_player_id")["screener_archetype"].to_dict()
    alias_map = _load_alias_map()

    p_map = rosters.drop_duplicates("playerId").set_index("playerId")["playerName"].to_dict()
    t_map = rosters.drop_duplicates("playerId").set_index("playerId")["teamName"].to_dict()

    scr = df_delayed[
        df_delayed["has_screen"].astype(bool)
        & df_delayed["beneficiary_id"].notna()
        & df_delayed["screener_id"].notna()
        & df_delayed["delta_xp"].notna()
    ].copy()
    if "in_half_court" in scr.columns:
        scr = scr[scr["in_half_court"].astype(bool)]

    prior_dxp = float(scr["delta_xp"].mean()) if not scr.empty else 0.0

    scr["ben_int"] = scr["beneficiary_id"].astype(int)
    scr["scr_int"] = scr["screener_id"].astype(int)
    scr["ben_canon"] = scr["ben_int"].map(lambda x: alias_map.get(x, x))
    scr["scr_canon"] = scr["scr_int"].map(lambda x: alias_map.get(x, x))

    scr["handler_archetype"] = scr["ben_canon"].map(h_arch_map).fillna(HANDLER_SCORER)
    scr["screener_archetype"] = scr["scr_canon"].map(s_arch_map).fillna(SCREENER_ROLLER)

    mat = scr.groupby(["handler_archetype", "screener_archetype"], as_index=False).agg(
        n_shots=("id", "count"),
        mean_delta_xp=("delta_xp", "mean"),
        std_delta_xp=("delta_xp", "std"),
        mean_xp=("xp", "mean"),
        mean_sep=("screen_separation_created_m", "mean"),
    )
    se_m = mat["std_delta_xp"].fillna(0.0) / np.sqrt(np.maximum(mat["n_shots"], 1))
    mat["ci95_half"] = 1.96 * se_m

    duos = scr.groupby(["ben_int", "scr_int", "handler_archetype", "screener_archetype"], as_index=False).agg(
        n_shots=("id", "count"),
        mean_delta_xp=("delta_xp", "mean"),
        std_delta_xp=("delta_xp", "std"),
        mean_xp=("xp", "mean"),
        mean_sep=("screen_separation_created_m", "mean"),
    )
    n_d = duos["n_shots"].astype(float)
    duos["eb_delta_xp"] = (n_d * duos["mean_delta_xp"] + eb_prior_k * prior_dxp) / (n_d + eb_prior_k)
    duos["reliability"] = np.where(duos["n_shots"] >= 30, "OK (N≥30)", "⚠️ Low N")
    duos["Handler"] = duos["ben_int"].map(p_map).fillna(duos["ben_int"].astype(str))
    duos["Screener"] = duos["scr_int"].map(p_map).fillna(duos["scr_int"].astype(str))
    duos["Team"] = duos["ben_int"].map(t_map).fillna("Unknown")
    duos["Duo"] = duos["Handler"] + " × " + duos["Screener"]
    return mat, duos


@st.cache_data(show_spinner=False)
def prepare_defensive_scouting(
    df_delayed: pd.DataFrame,
    df_screens: pd.DataFrame,
    matches: pd.DataFrame,
    def_team_id: int,
    eb_prior_k: float = 15.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute defensive coverage distribution (%) and EB-shrunk ΔxP conceded by coverage × FIBA zone."""
    del matches
    sc_team = df_screens[df_screens["defTeamId"] == def_team_id].copy()
    sh_team = df_delayed[
        (df_delayed["defTeamId"] == def_team_id)
        & df_delayed["has_screen"].astype(bool)
        & df_delayed["delta_xp"].notna()
    ].copy()
    if "in_half_court" in sh_team.columns:
        sh_team = sh_team[sh_team["in_half_court"].astype(bool)]

    prior_dxp = float(sh_team["delta_xp"].mean()) if not sh_team.empty else 0.0

    cov_counts = (
        sc_team.groupby("coverage", as_index=False)
        .agg(n_screens=("frame", "count"), sep_created_m=("separation_created_m", "mean"))
    )
    tot_sc = float(cov_counts["n_screens"].sum())
    cov_counts["pct_screens"] = (cov_counts["n_screens"] / tot_sc * 100.0) if tot_sc > 0 else 0.0

    cov_shots = (
        sh_team.groupby("screen_coverage", as_index=False)
        .agg(
            n_shots=("id", "count"),
            delta_xp_conceded=("delta_xp", "mean"),
            xp_conceded=("xp", "mean"),
        )
        .rename(columns={"screen_coverage": "coverage"})
    )

    cov_profile = cov_counts.merge(cov_shots, on="coverage", how="outer").fillna({
        "n_screens": 0, "pct_screens": 0.0, "n_shots": 0, "delta_xp_conceded": 0.0, "xp_conceded": 0.0, "sep_created_m": 0.0,
    })
    n_c = cov_profile["n_shots"].astype(float)
    cov_profile["eb_delta_xp_conceded"] = (n_c * cov_profile["delta_xp_conceded"] + eb_prior_k * prior_dxp) / (n_c + eb_prior_k)

    zone_cov = (
        sh_team.groupby(["screen_coverage", "fiba_zone"], as_index=False)
        .agg(
            n_shots=("id", "count"),
            delta_xp_conceded=("delta_xp", "mean"),
            xp_conceded=("xp", "mean"),
        )
    )
    n_z = zone_cov["n_shots"].astype(float)
    zone_cov["eb_delta_xp_conceded"] = (n_z * zone_cov["delta_xp_conceded"] + eb_prior_k * prior_dxp) / (n_z + eb_prior_k)
    return cov_profile, zone_cov


def render_duo_synergy_scouting_tab(
    df_delayed: pd.DataFrame,
    df_screens: pd.DataFrame,
    season_players: pd.DataFrame,
    rosters: pd.DataFrame,
    matches: pd.DataFrame,
) -> None:
    """Render Duo Synergy & Defensive Scouting UI with EB shrinkage and sample-size guards."""
    st.subheader("Duo Synergy (Handler × Screener) & Defensive Scouting")
    st.caption(
        "Combines season-level player archetypes (18 teams, 31–34 games/team) with half-court 25 fps `ΔxP`. "
        "Nominative duos and `Coverage × FIBA Zone` cells are ranked by **Empirical Bayes shrunk `ΔxP` (`k = 15`)** "
        "to suppress small-sample noise."
    )

    st.markdown("#### 1. Archetype Matrix & Top Duos (EB-Shrunk)")
    mat, duos = prepare_duo_synergy_tables(df_delayed, season_players, rosters, eb_prior_k=15.0)

    c1, c2 = st.columns([1.0, 1.3])
    with c1:
        piv = mat.pivot(index="handler_archetype", columns="screener_archetype", values="mean_delta_xp").fillna(0.0)
        piv_n = mat.pivot(index="handler_archetype", columns="screener_archetype", values="n_shots").fillna(0).astype(int)
        text_grid = [
            [f"{piv.iloc[i, j]:+.3f}<br>(N={piv_n.iloc[i, j]})" for j in range(piv.shape[1])]
            for i in range(piv.shape[0])
        ]
        fig_hm = go.Figure(data=go.Heatmap(
            z=piv.values,
            x=piv.columns.tolist(),
            y=piv.index.tolist(),
            colorscale="RdYlGn",
            zmid=0.0,
            text=text_grid,
            texttemplate="%{text}",
            hovertemplate="Handler: %{y}<br>Screener: %{x}<br>Mean ΔxP: %{z:+.4f}<extra></extra>",
        ))
        fig_hm.update_layout(
            title="Half-Court Mean ΔxP by Archetype Pair",
            template="plotly_dark",
            height=360,
            margin=dict(l=20, r=20, t=45, b=30),
        )
        st.plotly_chart(fig_hm, width="stretch")

    with c2:
        max_duo_n = max(2, int(duos["n_shots"].max())) if not duos.empty else 10
        min_duo_n = st.slider(
            "Minimum shots per duo (10 games @ 25 fps)",
            min_value=1,
            max_value=min(20, max_duo_n),
            value=min(8, max_duo_n),
            key="tab6_min_duo",
        )
        top10 = (
            duos[duos["n_shots"] >= min_duo_n]
            .sort_values(["eb_delta_xp", "n_shots"], ascending=[False, False])
            .head(10)
        )
        if top10.empty:
            st.info("No duos meet this minimum volume threshold.")
        else:
            st.caption("⚠️ Only 10 games are tracked at 25 fps — duos with `N < 30` are shrunk strongly toward the league mean.")
            st.dataframe(
                top10[["Duo", "Team", "n_shots", "reliability", "mean_xp", "mean_delta_xp", "eb_delta_xp"]]
                .rename(columns={
                    "n_shots": "N",
                    "reliability": "Flag",
                    "mean_xp": "xP",
                    "mean_delta_xp": "Raw ΔxP",
                    "eb_delta_xp": "EB ΔxP",
                })
                .style.format({
                    "xP": "{:.3f}",
                    "Raw ΔxP": "{:+.4f}",
                    "EB ΔxP": "{:+.4f}",
                }),
                width="stretch",
                hide_index=True,
            )

    st.markdown("---")
    st.markdown("#### 2. Defensive Coverage Scouting (`defTeamId`)")
    t_map: dict[int, str] = {}
    for m in matches.itertuples(index=False):
        t_map[int(m.home_team["id"])] = str(m.home_team["name"])
        t_map[int(m.away_team["id"])] = str(m.away_team["name"])

    def_teams = sorted(df_screens["defTeamId"].dropna().astype(int).unique().tolist())
    c_t, c_n = st.columns([1.6, 1.0])
    with c_t:
        sel_def_tid = st.selectbox(
            "Defending team (10 tracked games)",
            options=def_teams,
            format_func=lambda tid: f"{t_map.get(tid, str(tid))} (id={tid})",
            key="tab6_def_team",
        )
    with c_n:
        min_zone_n = st.slider("Min shots per Coverage × Zone cell", min_value=5, max_value=25, value=10, key="tab6_min_zone_n")

    cov_prof, zone_cov = prepare_defensive_scouting(df_delayed, df_screens, matches, sel_def_tid, eb_prior_k=15.0)
    zone_cov_filt = zone_cov[zone_cov["n_shots"] >= min_zone_n].copy()

    s1, s2 = st.columns(2)
    with s1:
        fig_cov = go.Figure()
        fig_cov.add_trace(go.Bar(
            name="% of screens defended",
            x=cov_prof["coverage"],
            y=cov_prof["pct_screens"],
            marker_color="#38bdf8",
            text=[f"{v:.1f}%" for v in cov_prof["pct_screens"]],
            textposition="outside",
            yaxis="y",
        ))
        fig_cov.add_trace(go.Scatter(
            name="EB-shrunk ΔxP conceded",
            x=cov_prof["coverage"],
            y=cov_prof["eb_delta_xp_conceded"],
            mode="lines+markers+text",
            marker=dict(color="#ef4444", size=10),
            line=dict(color="#ef4444", width=2),
            text=[f"{v:+.3f}" for v in cov_prof["eb_delta_xp_conceded"]],
            textposition="top center",
            yaxis="y2",
        ))
        fig_cov.update_layout(
            title=f"Coverage Profile — {t_map.get(sel_def_tid, str(sel_def_tid))}",
            template="plotly_dark",
            height=400,
            yaxis=dict(title="Share of screens (%)", side="left"),
            yaxis2=dict(title="EB ΔxP conceded (pts/shot)", side="right", overlaying="y", zeroline=True),
            legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center"),
            margin=dict(l=20, r=20, t=50, b=60),
        )
        st.plotly_chart(fig_cov, width="stretch")

    with s2:
        if zone_cov_filt.empty:
            st.info(f"No Coverage × Zone cells with ≥ {min_zone_n} shots for this team.")
        else:
            piv_z = zone_cov_filt.pivot(index="screen_coverage", columns="fiba_zone", values="eb_delta_xp_conceded")
            fig_z = px.imshow(
                piv_z,
                color_continuous_scale="RdYlGn_r",
                color_continuous_midpoint=0.0,
                text_auto=".3f",
                aspect="auto",
                title=f"EB ΔxP Conceded (N ≥ {min_zone_n}, red = vulnerable)",
            )
            fig_z.update_layout(template="plotly_dark", height=400, margin=dict(l=20, r=20, t=50, b=40))
            st.plotly_chart(fig_z, width="stretch")
            low_cells = int((zone_cov_filt["n_shots"] < 30).sum())
            if low_cells > 0:
                st.caption(f"⚠️ {low_cells}/{len(zone_cov_filt)} cells have `N < 30`; values are Empirical Bayes shrunk (`k = 15`).")
