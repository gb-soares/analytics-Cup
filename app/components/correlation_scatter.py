"""Tab 3: Configurable 2D Correlation Analyzer (Players & Teams)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats


@st.cache_data(show_spinner=False)
def _prepare_micro_player_metrics(
    df_shots: pd.DataFrame,
    df_screens: pd.DataFrame,
    rosters: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate 10-game micro metrics per player for 2D scatter exploration."""
    p_map = rosters.drop_duplicates("playerId").set_index("playerId")["playerName"].to_dict()
    t_map = rosters.drop_duplicates("playerId").set_index("playerId")["teamName"].to_dict()

    sh = df_shots.groupby("shooterId", as_index=False).agg(
        micro_shots=("id", "count"),
        micro_xp_mean=("xp", "mean"),
        micro_pps=("points_scored", "mean"),
        micro_open_rate=("contestLevel", lambda s: float(s.isin(["open", "light"]).mean())),
        micro_screened_shot_share=("has_screen", "mean"),
    ).rename(columns={"shooterId": "player_id"})
    sh["micro_pps_minus_xp"] = sh["micro_pps"] - sh["micro_xp_mean"]

    sh_scr = df_shots[df_shots["has_screen"]].groupby("shooterId", as_index=False).agg(
        micro_screened_shots=("id", "count"),
        micro_delta_xp_mean=("delta_xp", "mean"),
        micro_delta_screen_mean=("delta_xp_screen_creation", "mean"),
        micro_delta_read_mean=("delta_xp_offensive_read", "mean"),
    ).rename(columns={"shooterId": "player_id"})

    ben_sc = df_screens.groupby("beneficiaryId", as_index=False).agg(
        micro_screens_used=("frame", "count"),
        micro_onball_used=("screen_family", lambda s: int((s == "on_ball").sum())),
        micro_offball_used=("screen_family", lambda s: int((s == "off_ball").sum())),
        micro_sep_created_used_m=("separation_created_m", "mean"),
    ).rename(columns={"beneficiaryId": "player_id"})

    scr_sc = df_screens.groupby("screenerId", as_index=False).agg(
        micro_screens_set=("frame", "count"),
        micro_onball_set=("screen_family", lambda s: int((s == "on_ball").sum())),
        micro_offball_set=("screen_family", lambda s: int((s == "off_ball").sum())),
        micro_sep_created_set_m=("separation_created_m", "mean"),
    ).rename(columns={"screenerId": "player_id"})

    merged = (
        sh.merge(sh_scr, on="player_id", how="outer")
        .merge(ben_sc, on="player_id", how="outer")
        .merge(scr_sc, on="player_id", how="outer")
    )
    merged["player_name"] = merged["player_id"].map(p_map).fillna(merged["player_id"].astype(str))
    merged["team_name"] = merged["player_id"].map(t_map).fillna("Inconnu")
    merged["micro_total_screens_involved"] = merged["micro_screens_used"].fillna(0) + merged["micro_screens_set"].fillna(0)
    merged["micro_onball_share_used"] = merged["micro_onball_used"] / merged["micro_screens_used"].replace(0, np.nan)
    return merged


@st.cache_data(show_spinner=False)
def _prepare_micro_team_metrics(
    df_shots: pd.DataFrame,
    df_screens: pd.DataFrame,
    matches: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate 10-game micro metrics per offensive team."""
    t_map: dict[int, str] = {}
    for _, m in matches.iterrows():
        t_map[int(m["home_team"]["id"])] = str(m["home_team"]["name"])
        t_map[int(m["away_team"]["id"])] = str(m["away_team"]["name"])

    sh = df_shots.groupby("offTeamId", as_index=False).agg(
        micro_shots=("id", "count"),
        micro_xp_mean=("xp", "mean"),
        micro_pps=("points_scored", "mean"),
        micro_open_rate=("contestLevel", lambda s: float(s.isin(["open", "light"]).mean())),
        micro_screened_shot_share=("has_screen", "mean"),
    )
    sh["micro_pps_minus_xp"] = sh["micro_pps"] - sh["micro_xp_mean"]

    sh_scr = df_shots[df_shots["has_screen"]].groupby("offTeamId", as_index=False).agg(
        micro_delta_xp_mean=("delta_xp", "mean"),
        micro_delta_screen_mean=("delta_xp_screen_creation", "mean"),
        micro_delta_read_mean=("delta_xp_offensive_read", "mean"),
    )

    sc = df_screens.groupby("offTeamId", as_index=False).agg(
        micro_total_screens=("frame", "count"),
        micro_onball_screens=("screen_family", lambda s: int((s == "on_ball").sum())),
        micro_offball_screens=("screen_family", lambda s: int((s == "off_ball").sum())),
        micro_sep_created_m=("separation_created_m", "mean"),
    )
    sc["micro_offball_screen_share"] = sc["micro_offball_screens"] / sc["micro_total_screens"].replace(0, np.nan)

    out = sh.merge(sh_scr, on="offTeamId", how="outer").merge(sc, on="offTeamId", how="outer")
    out["team_name"] = out["offTeamId"].map(t_map).fillna(out["offTeamId"].astype(str))
    return out


def render_correlation_scatter(
    season_players: pd.DataFrame,
    season_teams: pd.DataFrame,
    df_shots: pd.DataFrame,
    df_screens: pd.DataFrame,
    rosters: pd.DataFrame,
    matches: pd.DataFrame,
) -> None:
    """Render Tab 3 UI."""
    st.subheader("Analyseur de corrélations 2D (Joueurs & Équipes)")
    st.caption(
        "Croisez librement une métrique liée aux **écrans** (Axe X) et une métrique liée au **scoring / qualité de tir** (Axe Y) "
        "à l'échelle saison complète (293 matchs) ou sur l'échantillon tracking 25 fps (10 matchs, incluant `xP` et `ΔxP`)."
    )
    with st.expander("Comment interpréter cette vue ?", expanded=False):
        st.markdown(
            "- **Validation Macro (293 matchs) vs Micro (10 matchs)** : utilisez le mode *Saison complète* pour vérifier la stabilité "
            "des tendances de volume/adresse sur 293 matchs, et le mode *Tracking 25 fps* pour relier ces profils au `xP` et au `ΔxP`.\n"
            "- **Prudence statistique** : la droite OLS et le `R²` mesurent une corrélation descriptive (pas un effet causal) ; "
            "filtrez par volume minimum pour éviter les outliers à faible échantillon."
        )

    c1, c2, c3 = st.columns([1.4, 1.2, 1.0])
    with c1:
        dataset_mode = st.selectbox(
            "Échelle d'analyse",
            [
                "Joueurs — Saison complète (293 matchs)",
                "Équipes — Saison complète (293 matchs)",
                "Joueurs — Échantillon tracking (10 matchs, xP & ΔxP)",
                "Équipes — Échantillon tracking (10 matchs, xP & ΔxP)",
            ],
            key="corr_scope",
        )
    with c2:
        show_reg = st.checkbox("Afficher droite OLS + Pearson r / R²", value=True, key="corr_ols")
    with c3:
        show_labels = st.checkbox("Afficher les noms sur le nuage", value=True, key="corr_lbl")

    is_season = "Saison complète" in dataset_mode
    is_player = "Joueurs" in dataset_mode

    if is_season:
        base_df = season_players.copy() if is_player else season_teams.copy()
        gp_col = "games_played" if is_player else "team_games_approx"
        gp_safe = base_df[gp_col].replace(0, np.nan) if gp_col in base_df.columns else np.nan
        h_tot = base_df["handler_total_picks"].fillna(0)
        s_tot = base_df["screener_total_picks"].fillna(0)
        tot_p = h_tot + s_tot

        base_df["total_picks_involved"] = tot_p
        base_df["total_picks_per_game"] = tot_p / gp_safe
        base_df["picks_per_attempt"] = tot_p / base_df["attempts"].replace(0, np.nan)
        base_df["handler_share"] = h_tot / tot_p.replace(0, np.nan)
        base_df["screener_share"] = s_tot / tot_p.replace(0, np.nan)
        base_df["handler_aggr_def_rate"] = (
            base_df.get("handler_picks_vs_blitz", 0).fillna(0) + base_df.get("handler_picks_vs_ice", 0).fillna(0)
        ) / h_tot.replace(0, np.nan)
        base_df["screener_aggr_def_rate"] = (
            base_df.get("screener_picks_vs_blitz", 0).fillna(0) + base_df.get("screener_picks_vs_show", 0).fillna(0)
        ) / s_tot.replace(0, np.nan)
        base_df["drives_screen_share"] = (
            base_df.get("category_pick_rate", 0).fillna(0)
            + base_df.get("category_handoff_rate", 0).fillna(0)
            + base_df.get("category_off_ball_screen_rate", 0).fillna(0)
        )
        base_df["combined_screen_ppp"] = (
            base_df.get("handler_points", 0).fillna(0) + base_df.get("screener_points", 0).fillna(0)
        ) / tot_p.replace(0, np.nan)
        base_df["screen_ppp_vs_pps_diff"] = base_df["combined_screen_ppp"] - base_df.get("points_per_shot", np.nan)
        base_df["handler_direct_creation_per_pick"] = (
            base_df.get("handler_points", 0).fillna(0) + 2.0 * base_df.get("handler_assist", 0).fillna(0)
        ) / h_tot.replace(0, np.nan)
        base_df["cns_to_od_ratio"] = base_df.get("cns_attempts", np.nan) / base_df.get("od_attempts", pd.Series(np.nan, index=base_df.index)).replace(0, np.nan)

        x_options = {
            "Volume total d'écrans directs (porteur + poseur) / match": "total_picks_per_game",
            "Densité d'écrans directs par tir tenté": "picks_per_attempt",
            "Taux de défenses agressives subies porteur (% Blitz + Ice)": "handler_aggr_def_rate",
            "Taux de défenses agressives subies poseur (% Blitz + Show)": "screener_aggr_def_rate",
            "Part des drives créés sur écran (PnR + DHO + Off-ball)": "drives_screen_share",
            "Volume écrans utilisés (porteur de balle) / match": "handler_picks_per_game",
            "Volume écrans posés (poseur) / match": "screener_picks_per_game",
            "Part porteur vs poseur (% porteur)": "handler_share",
            "% écrans porteur vs Switch": "handler_share_vs_switch",
            "% écrans poseur vs Drop (Soft)": "screener_share_vs_soft",
        }
        y_options = {
            "PPP pondéré sur écran (porteur + poseur)": "combined_screen_ppp",
            "Différentiel PPP sur écran vs PPS global": "screen_ppp_vs_pps_diff",
            "Création directe porteur (Points + Passes décisives / écran)": "handler_direct_creation_per_pick",
            "Part de tirs près du cercle (Rim attempt rate)": "rim_attempt_rate",
            "Ratio Catch-and-Shoot / Off-Dribble": "cns_to_od_ratio",
            "eFG% global": "efg_percentage",
            "Points par tir (PPS)": "points_per_shot",
            "Fréquence de tirs ouverts / légèrement contestés": "open_or_light_rate",
            "PPP en porteur sur écran (handler_ppp)": "handler_ppp",
            "PPP en poseur sur écran (screener_ppp)": "screener_ppp",
            "Part de tirs à 3 points (3PA rate)": "three_pa_rate",
        }
        label_col = "player_name" if is_player else "team_name"
        color_col = "team_name" if is_player else None
        vol_col = "attempts"
        slider_min, slider_max, default_min_vol = (20, 400, 60) if is_player else (1500, 2300, 1700)
    else:
        base_df = (
            _prepare_micro_player_metrics(df_shots, df_screens, rosters)
            if is_player
            else _prepare_micro_team_metrics(df_shots, df_screens, matches)
        )
        x_options = {
            "Total écrans impliqués (25 fps)": "micro_total_screens_involved" if is_player else "micro_total_screens",
            "Écrans utilisés (bénéficiaire 25 fps)": "micro_screens_used" if is_player else "micro_onball_screens",
            "Écrans posés (poseur 25 fps)": "micro_screens_set" if is_player else "micro_offball_screens",
            "Part d'écrans off-ball / total": "micro_offball_screen_share" if not is_player else "micro_onball_share_used",
            "Séparation moyenne créée (bénéficiaire, m)": "micro_sep_created_used_m" if is_player else "micro_sep_created_m",
            "Séparation moyenne créée (poseur, m)": "micro_sep_created_set_m" if is_player else "micro_sep_created_m",
            "Part de tirs précédés d'un écran": "micro_screened_shot_share",
        }
        y_options = {
            "xP moyen (qualité situationnelle pure)": "micro_xp_mean",
            "ΔxP moyen (gain causal vs sans écran)": "micro_delta_xp_mean",
            "ΔxP création spatiale (pose d'écran)": "micro_delta_screen_mean",
            "ΔxP lecture offensive (conversion)": "micro_delta_read_mean",
            "PPS réel (points par tir)": "micro_pps",
            "Sur-performance réelle (PPS - xP)": "micro_pps_minus_xp",
            "Fréquence de tirs ouverts / légers": "micro_open_rate",
        }
        label_col = "player_name" if is_player else "team_name"
        color_col = "team_name" if is_player else None
        vol_col = "micro_shots"
        slider_min, slider_max, default_min_vol = (5, 80, 15) if is_player else (5, 80, 25)

    # Filter available keys actually present in base_df
    x_options = {k: v for k, v in x_options.items() if v in base_df.columns}
    y_options = {k: v for k, v in y_options.items() if v in base_df.columns}

    s1, s2, s3 = st.columns([1.4, 1.4, 1.0])
    with s1:
        x_label = st.selectbox("Axe X — Métrique liée aux écrans", list(x_options.keys()), key="corr_x")
    with s2:
        y_label = st.selectbox("Axe Y — Métrique scoring / qualité de tir", list(y_options.keys()), key="corr_y")
    with s3:
        min_vol = st.slider(f"Volume min ({vol_col})", slider_min, slider_max, default_min_vol, key="corr_vol")

    x_col = x_options[x_label]
    y_col = y_options[y_label]

    plot_df = base_df[base_df[vol_col].fillna(0) >= min_vol].dropna(subset=[x_col, y_col]).copy()
    if len(plot_df) < 3:
        st.warning("Trop peu d'observations après filtrage du volume minimal. Réduisez le seuil.")
        return

    # Optional highlight search
    highlight_opts = ["Aucun"] + sorted(plot_df[label_col].astype(str).unique().tolist())
    sel_hl = st.selectbox("Mettre en évidence un joueur / une équipe", highlight_opts, key="corr_hl")

    x_vals = plot_df[x_col].to_numpy(dtype=float)
    y_vals = plot_df[y_col].to_numpy(dtype=float)
    r_val, p_val = stats.pearsonr(x_vals, y_vals)
    slope, intercept = np.polyfit(x_vals, y_vals, 1)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Observations (N)", f"{len(plot_df)}")
    m2.metric("Corrélation Pearson (r)", f"{r_val:+.3f}")
    m3.metric("R² (variance expliquée)", f"{r_val**2:.3f}")
    m4.metric("p-value", f"{p_val:.4f}")

    # Non-overlapping smart labels (extremes + Focus + greedy spacing)
    if show_labels:
        x_span = max(float(np.ptp(x_vals)), 1e-9)
        y_span = max(float(np.ptp(y_vals)), 1e-9)
        x_n = (x_vals - np.min(x_vals)) / x_span
        y_n = (y_vals - np.min(y_vals)) / y_span
        priority = set([int(np.argmin(x_vals)), int(np.argmax(x_vals)), int(np.argmin(y_vals)), int(np.argmax(y_vals))])
        placed: list[tuple[float, float]] = []
        disp_labels = [""] * len(plot_df)
        raw_names = plot_df[label_col].astype(str).tolist()
        for idx_i in list(priority) + [i for i in range(len(plot_df)) if i not in priority]:
            px_i, py_i = float(x_n[idx_i]), float(y_n[idx_i])
            if idx_i in priority or all(np.hypot(px_i - qx, py_i - qy) >= 0.11 for qx, qy in placed):
                disp_labels[idx_i] = raw_names[idx_i]
                placed.append((px_i, py_i))
        plot_df["_smart_label"] = disp_labels

    fig = px.scatter(
        plot_df,
        x=x_col,
        y=y_col,
        size=vol_col,
        color=color_col if (color_col and plot_df[color_col].nunique() <= 20) else None,
        text="_smart_label" if show_labels else None,
        hover_name=label_col,
        hover_data={vol_col: True, x_col: ":.3f", y_col: ":.3f", **({"_smart_label": False} if show_labels else {})},
        template="plotly_dark",
        height=560,
    )
    if show_labels:
        fig.update_traces(textposition="top center", textfont=dict(size=10))

    if show_reg:
        xs_line = np.linspace(float(np.min(x_vals)), float(np.max(x_vals)), 50)
        fig.add_trace(
            go.Scatter(
                x=xs_line,
                y=slope * xs_line + intercept,
                mode="lines",
                name=f"OLS (r={r_val:+.3f}, R²={r_val**2:.3f})",
                line=dict(color="#facc15", width=2, dash="dash"),
            )
        )

    if sel_hl != "Aucun":
        hl_row = plot_df[plot_df[label_col].astype(str) == sel_hl]
        if not hl_row.empty:
            fig.add_trace(
                go.Scatter(
                    x=hl_row[x_col],
                    y=hl_row[y_col],
                    mode="markers+text",
                    marker=dict(size=22, color="rgba(0,0,0,0)", line=dict(color="#22c55e", width=3)),
                    text=hl_row[label_col],
                    textposition="bottom center",
                    textfont=dict(color="#4ade80", size=12),
                    name=f"Focus: {sel_hl}",
                )
            )

    fig.update_layout(
        xaxis_title=x_label,
        yaxis_title=y_label,
        margin=dict(l=30, r=20, t=35, b=35),
    )
    st.plotly_chart(fig, width="stretch")

    with st.expander("Voir la table de données sous-jacente"):
        show_cols = [label_col] + ([color_col] if color_col and color_col in plot_df.columns else []) + [vol_col, x_col, y_col]
        st.dataframe(plot_df[show_cols].sort_values(y_col, ascending=False).round(4), width="stretch")
