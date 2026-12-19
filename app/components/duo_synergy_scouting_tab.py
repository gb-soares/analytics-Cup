"""Tab 6: Duo Synergy (Ball Handler x Screener Archetypes) & Defensive Coverage Scouting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import ALIASES_CSV

HANDLER_SCORER = "Créateur Scoreur"
HANDLER_PASSER = "Gestionnaire / Passeur"
SCREENER_POPPER = "Popper / Extérieur"
SCREENER_ROLLER = "Roller Intérieur"


@st.cache_data(show_spinner=False)
def _load_alias_map() -> dict[int, int]:
    """Load player_id -> canonical_player_id alias map if available."""
    if not ALIASES_CSV.exists():
        return {}
    al = pd.read_csv(ALIASES_CSV)
    return dict(zip(al["player_id"].astype(int), al["canonical_player_id"].astype(int)))


@st.cache_data(show_spinner=False)
def classify_player_archetypes(season_players: pd.DataFrame) -> pd.DataFrame:
    """Classify 293-game players into Handler and Screener archetypes."""
    df = season_players.copy()
    df["rim_attempt_rate"] = df["rim_attempts"].fillna(0.0) / df["attempts"].replace(0, np.nan)

    # Handler classification among active ball handlers
    h_active = df[df["handler_picks_per_game"].fillna(0) >= 0.5]
    h_shot_med = float(h_active["handler_shot_taken_pct"].median()) if not h_active.empty else 0.30
    h_ast_med = float(h_active["handler_assist_rate"].median()) if not h_active.empty else 0.15

    # Screener classification among active screeners
    s_active = df[df["screener_picks_per_game"].fillna(0) >= 0.5]
    s_3pa_med = float(s_active["three_pa_rate"].median()) if not s_active.empty else 0.25
    s_rim_med = float(s_active["rim_attempt_rate"].median()) if not s_active.empty else 0.40

    def _handler_arch(r: pd.Series) -> str:
        ast = float(r["handler_assist_rate"]) if pd.notna(r.get("handler_assist_rate")) else 0.0
        sht = float(r["handler_shot_taken_pct"]) if pd.notna(r.get("handler_shot_taken_pct")) else 0.0
        # Compare standardized preference toward passing vs scoring
        if (ast - h_ast_med) > (sht - h_shot_med):
            return HANDLER_PASSER
        return HANDLER_SCORER

    def _screener_arch(r: pd.Series) -> str:
        tpa = float(r["three_pa_rate"]) if pd.notna(r.get("three_pa_rate")) else 0.0
        rim = float(r["rim_attempt_rate"]) if pd.notna(r.get("rim_attempt_rate")) else 0.0
        sc3 = float(r["screener_score_3pt"]) if pd.notna(r.get("screener_score_3pt")) else 0.0
        sc2 = float(r["screener_score_2pt"]) if pd.notna(r.get("screener_score_2pt")) else 0.0
        if (tpa - s_3pa_med) >= (rim - s_rim_med) or (sc3 > sc2 and tpa >= 0.25):
            return SCREENER_POPPER
        return SCREENER_ROLLER

    df["handler_archetype"] = df.apply(_handler_arch, axis=1)
    df["screener_archetype"] = df.apply(_screener_arch, axis=1)
    return df[["canonical_player_id", "player_name", "team_name", "handler_archetype", "screener_archetype"]]


@st.cache_data(show_spinner=False)
def prepare_duo_synergy_tables(
    df_delayed: pd.DataFrame,
    season_players: pd.DataFrame,
    rosters: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build Archetype x Archetype heatmap data and nominative Duo (Porteur x Poseur) stats."""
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
    ].copy()

    scr["ben_int"] = scr["beneficiary_id"].astype(int)
    scr["scr_int"] = scr["screener_id"].astype(int)
    scr["ben_canon"] = scr["ben_int"].map(lambda x: alias_map.get(x, x))
    scr["scr_canon"] = scr["scr_int"].map(lambda x: alias_map.get(x, x))

    scr["handler_archetype"] = scr["ben_canon"].map(h_arch_map).fillna(HANDLER_SCORER)
    scr["screener_archetype"] = scr["scr_canon"].map(s_arch_map).fillna(SCREENER_ROLLER)

    # Archetype matrix
    mat = scr.groupby(["handler_archetype", "screener_archetype"], as_index=False).agg(
        n_shots=("id", "count"),
        mean_delta_xp=("delta_xp", "mean"),
        mean_xp=("xp", "mean"),
        mean_sep=("screen_separation_created_m", "mean"),
    )

    # Nominative duos
    duos = scr.groupby(["ben_int", "scr_int", "handler_archetype", "screener_archetype"], as_index=False).agg(
        n_shots=("id", "count"),
        mean_delta_xp=("delta_xp", "mean"),
        mean_xp=("xp", "mean"),
        mean_sep=("screen_separation_created_m", "mean"),
    )
    duos["Porteur"] = duos["ben_int"].map(p_map).fillna(duos["ben_int"].astype(str))
    duos["Poseur"] = duos["scr_int"].map(p_map).fillna(duos["scr_int"].astype(str))
    duos["Équipe"] = duos["ben_int"].map(t_map).fillna("Inconnu")
    duos["Duo"] = duos["Porteur"] + " × " + duos["Poseur"]
    return mat, duos


@st.cache_data(show_spinner=False)
def prepare_defensive_scouting(
    df_delayed: pd.DataFrame,
    df_screens: pd.DataFrame,
    matches: pd.DataFrame,
    def_team_id: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute defensive coverage distribution (%) and Delta xP conceded by coverage & FIBA zone."""
    sc_team = df_screens[df_screens["defTeamId"] == def_team_id].copy()
    sh_team = df_delayed[
        (df_delayed["defTeamId"] == def_team_id) & (df_delayed["has_screen"].astype(bool))
    ].copy()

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

    zone_cov = (
        sh_team.groupby(["screen_coverage", "fiba_zone"], as_index=False)
        .agg(
            n_shots=("id", "count"),
            delta_xp_conceded=("delta_xp", "mean"),
            xp_conceded=("xp", "mean"),
        )
    )
    return cov_profile, zone_cov


def render_duo_synergy_scouting_tab(
    df_delayed: pd.DataFrame,
    df_screens: pd.DataFrame,
    season_players: pd.DataFrame,
    rosters: pd.DataFrame,
    matches: pd.DataFrame,
) -> None:
    """Render Tab 6 UI."""
    st.subheader("Synergie des duos (Porteur × Poseur) & Scouting défensif")
    st.caption(
        "Croise les archétypes de binômes (calculés sur les 293 matchs saison) avec le gain `ΔxP` sur 25 fps, "
        "et identifie les vulnérabilités défensives par couverture et par zone FIBA (`defTeamId`)."
    )
    with st.expander("Comment interpréter cette vue ?", expanded=False):
        st.markdown(
            "- **Synergie offensive** : la matrice `Porteur × Poseur` révèle quels profils saisonniers (ex. *Gestionnaire × Popper*) "
            "maximisent le `ΔxP` et la séparation créée (`m`).\n"
            "- **Scouting défensif** : sélectionnez un adversaire (`defTeamId`) pour identifier sa couverture la plus fréquente "
            "et la combinaison `Couverture × Zone FIBA` où il concède le plus de `ΔxP`."
        )

    # --- Section 1: Duo Archetypes & Top 10 ---
    st.markdown("### 1. Matrice des archétypes (Porteur × Poseur) & Top 10 duos")
    mat, duos = prepare_duo_synergy_tables(df_delayed, season_players, rosters)

    c1, c2 = st.columns([1.05, 1.25])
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
            hovertemplate="Porteur : %{y}<br>Poseur : %{x}<br>ΔxP moyen : %{z:+.4f}<extra></extra>",
        ))
        fig_hm.update_layout(
            title="ΔxP moyen par archétype (Porteur × Poseur)",
            template="plotly_dark",
            height=380,
            margin=dict(l=20, r=20, t=50, b=30),
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    with c2:
        max_duo_n = max(2, int(duos["n_shots"].max())) if not duos.empty else 5
        min_duo_n = st.slider(
            "Volume minimum de tirs du duo (10 matchs 25 fps)",
            min_value=1,
            max_value=min(15, max_duo_n),
            value=min(4, max_duo_n),
            key="tab6_min_duo",
        )
        top10 = (
            duos[duos["n_shots"] >= min_duo_n]
            .sort_values(["mean_delta_xp", "n_shots"], ascending=[False, False])
            .head(10)
        )
        if top10.empty:
            st.info("Aucun duo ne dépasse ce seuil de volume.")
        else:
            st.dataframe(
                top10[["Duo", "Équipe", "handler_archetype", "screener_archetype", "n_shots", "mean_xp", "mean_delta_xp", "mean_sep"]]
                .rename(columns={
                    "handler_archetype": "Arch. Porteur",
                    "screener_archetype": "Arch. Poseur",
                    "n_shots": "Tirs (N)",
                    "mean_xp": "xP moyen",
                    "mean_delta_xp": "ΔxP moyen",
                    "mean_sep": "Séparation (m)",
                })
                .style.format({
                    "xP moyen": "{:.3f}",
                    "ΔxP moyen": "{:+.4f}",
                    "Séparation (m)": "{:.2f}",
                }),
                use_container_width=True,
                hide_index=True,
            )

    st.markdown("---")

    # --- Section 2: Defensive Scouting ---
    st.markdown("### 2. Scouting des vulnérabilités défensives par équipe (`defTeamId`)")
    t_map: dict[int, str] = {}
    for _, m in matches.iterrows():
        t_map[int(m["home_team"]["id"])] = str(m["home_team"]["name"])
        t_map[int(m["away_team"]["id"])] = str(m["away_team"]["name"])

    def_teams = sorted(df_screens["defTeamId"].dropna().astype(int).unique().tolist())
    sel_def_tid = st.selectbox(
        "Équipe en défense (10 matchs 25 fps)",
        options=def_teams,
        format_func=lambda tid: f"{t_map.get(tid, str(tid))} (id={tid})",
        key="tab6_def_team",
    )

    cov_prof, zone_cov = prepare_defensive_scouting(df_delayed, df_screens, matches, sel_def_tid)

    s1, s2 = st.columns(2)
    with s1:
        fig_cov = go.Figure()
        fig_cov.add_trace(go.Bar(
            name="% des couvertures",
            x=cov_prof["coverage"],
            y=cov_prof["pct_screens"],
            marker_color="#38bdf8",
            text=[f"{v:.1f}%" for v in cov_prof["pct_screens"]],
            textposition="outside",
            yaxis="y",
        ))
        fig_cov.add_trace(go.Scatter(
            name="ΔxP concédé",
            x=cov_prof["coverage"],
            y=cov_prof["delta_xp_conceded"],
            mode="lines+markers+text",
            marker=dict(color="#ef4444", size=10),
            line=dict(color="#ef4444", width=2),
            text=[f"{v:+.3f}" for v in cov_prof["delta_xp_conceded"]],
            textposition="top center",
            yaxis="y2",
        ))
        fig_cov.update_layout(
            title=f"Profil défensif — {t_map.get(sel_def_tid, str(sel_def_tid))}",
            template="plotly_dark",
            height=410,
            yaxis=dict(title="Part des écrans (%)", side="left"),
            yaxis2=dict(title="ΔxP concédé (pts/tir)", side="right", overlaying="y", zeroline=True),
            legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center"),
            margin=dict(l=20, r=20, t=50, b=60),
        )
        st.plotly_chart(fig_cov, use_container_width=True)

    with s2:
        if zone_cov.empty:
            st.info("Pas assez de tirs concédés après écran pour la carte couverture × zone.")
        else:
            piv_z = zone_cov.pivot(index="screen_coverage", columns="fiba_zone", values="delta_xp_conceded")
            fig_z = px.imshow(
                piv_z,
                color_continuous_scale="RdYlGn_r",
                color_continuous_midpoint=0.0,
                text_auto=".3f",
                aspect="auto",
                title="ΔxP concédé par couverture × zone FIBA (rouge = vulnérable)",
            )
            fig_z.update_layout(template="plotly_dark", height=410, margin=dict(l=20, r=20, t=50, b=40))
            st.plotly_chart(fig_z, use_container_width=True)
