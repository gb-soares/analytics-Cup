"""Tab 1: Contextual FIBA Half-Court Shot & Screen Explorer (mplbasketball + Plotly)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.lines import Line2D
from mplbasketball import Court

from src.config import HOOP_X_M, HOOP_Y_M


def _build_lookup_maps(rosters: pd.DataFrame, matches: pd.DataFrame) -> tuple[dict[int, str], dict[int, str]]:
    """Build player_id -> playerName and team_id -> teamName maps."""
    p_map = (
        rosters.drop_duplicates("playerId")
        .set_index("playerId")["playerName"]
        .to_dict()
    )
    t_map: dict[int, str] = {}
    for _, m in matches.iterrows():
        t_map[int(m["home_team"]["id"])] = str(m["home_team"]["name"])
        t_map[int(m["away_team"]["id"])] = str(m["away_team"]["name"])
    return p_map, t_map


def _plot_fiba_half_court_shots(
    df_filt: pd.DataFrame,
    color_mode: str,
    show_screen_links: bool,
) -> plt.Figure:
    """Render filtered shots and optional screen origin links on a FIBA half-court (meters)."""
    court = Court(court_type="fiba", origin="center", units="m")
    fig, ax = plt.subplots(figsize=(9.5, 7.2), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    court.draw(
        ax=ax,
        orientation="hl",
        court_color="#1e293b",
        paint_color="#283548",
        line_color="#cbd5e1",
        line_width=0.06,
    )
    ax.set_xlim(-14.6, 0.8)
    ax.set_ylim(-8.1, 8.1)

    if df_filt.empty:
        ax.text(-7.0, 0.0, "Aucun tir ne correspond aux filtres", color="#f8fafc", ha="center", va="center", fontsize=12)
        return fig

    # Optional screen-to-shot vectors
    if show_screen_links:
        screened = df_filt[df_filt["has_screen"] & df_filt["screen_x_m"].notna()]
        for _, r in screened.head(300).iterrows():
            ax.plot(
                [r["screen_x_m"], r["loc_x_m"]],
                [r["screen_y_m"], r["loc_y_m"]],
                color="#38bdf8",
                alpha=0.35,
                linewidth=0.9,
                linestyle="--",
                zorder=2,
            )
            ax.scatter(
                r["screen_x_m"],
                r["screen_y_m"],
                marker="^",
                s=28,
                color="#38bdf8",
                alpha=0.55,
                edgecolors="none",
                zorder=3,
            )

    # Scatter shots
    made = df_filt["outcome"].astype(bool)
    if color_mode == "Gain ΔxP":
        vals = df_filt["delta_xp"].fillna(0.0).to_numpy()
        vmax = max(0.25, float(np.nanquantile(np.abs(vals), 0.95))) if len(vals) else 0.25
        sc_made = ax.scatter(
            df_filt.loc[made, "loc_x_m"],
            df_filt.loc[made, "loc_y_m"],
            c=vals[made],
            cmap="RdYlGn",
            vmin=-vmax,
            vmax=vmax,
            marker="o",
            s=62,
            edgecolors="#ffffff",
            linewidths=0.7,
            alpha=0.9,
            zorder=5,
        )
        ax.scatter(
            df_filt.loc[~made, "loc_x_m"],
            df_filt.loc[~made, "loc_y_m"],
            c=vals[~made],
            cmap="RdYlGn",
            vmin=-vmax,
            vmax=vmax,
            marker="X",
            s=52,
            edgecolors="#0f172a",
            linewidths=0.5,
            alpha=0.75,
            zorder=4,
        )
        cbar = fig.colorbar(sc_made, ax=ax, fraction=0.036, pad=0.02)
        cbar.set_label("ΔxP (vs tirs sans écran appariés)", color="#e2e8f0", fontsize=9)
        cbar.ax.yaxis.set_tick_params(color="#e2e8f0", labelcolor="#e2e8f0")
    elif color_mode == "Expected Points (xP)":
        vals = df_filt["xp"].to_numpy()
        sc_made = ax.scatter(
            df_filt.loc[made, "loc_x_m"],
            df_filt.loc[made, "loc_y_m"],
            c=vals[made],
            cmap="viridis",
            vmin=0.5,
            vmax=1.6,
            marker="o",
            s=62,
            edgecolors="#ffffff",
            linewidths=0.7,
            alpha=0.9,
            zorder=5,
        )
        ax.scatter(
            df_filt.loc[~made, "loc_x_m"],
            df_filt.loc[~made, "loc_y_m"],
            c=vals[~made],
            cmap="viridis",
            vmin=0.5,
            vmax=1.6,
            marker="X",
            s=52,
            edgecolors="#0f172a",
            linewidths=0.5,
            alpha=0.75,
            zorder=4,
        )
        cbar = fig.colorbar(sc_made, ax=ax, fraction=0.036, pad=0.02)
        cbar.set_label("xP situationnel (pts attendus)", color="#e2e8f0", fontsize=9)
        cbar.ax.yaxis.set_tick_params(color="#e2e8f0", labelcolor="#e2e8f0")
    else:
        ax.scatter(
            df_filt.loc[made, "loc_x_m"],
            df_filt.loc[made, "loc_y_m"],
            c="#22c55e",
            marker="o",
            s=60,
            edgecolors="#ffffff",
            linewidths=0.6,
            alpha=0.88,
            label="Réussi",
            zorder=5,
        )
        ax.scatter(
            df_filt.loc[~made, "loc_x_m"],
            df_filt.loc[~made, "loc_y_m"],
            c="#ef4444",
            marker="X",
            s=52,
            edgecolors="#0f172a",
            linewidths=0.5,
            alpha=0.75,
            label="Manqué",
            zorder=4,
        )

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#94a3b8", markeredgecolor="#ffffff", markersize=8, label="Tir réussi"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="#94a3b8", markeredgecolor="#0f172a", markersize=8, label="Tir manqué"),
    ]
    if show_screen_links:
        legend_handles.append(
            Line2D([0], [0], marker="^", color="#38bdf8", linestyle="--", markersize=7, label="Position écran (25fps)")
        )
    ax.legend(handles=legend_handles, loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
    ax.set_title(
        f"Demi-terrain FIBA (28m × 15m | 3pts 6,75m / 6,60m) — {len(df_filt)} tirs affichés",
        color="#f8fafc",
        fontsize=11,
        pad=10,
    )
    fig.tight_layout()
    return fig


def render_shot_screen_explorer(
    df_shots: pd.DataFrame,
    df_screens: pd.DataFrame,
    rosters: pd.DataFrame,
    matches: pd.DataFrame,
) -> None:
    """Render Tab 1 UI."""
    st.subheader("Explorateur contextuel des tirs et écrans (Demi-terrain FIBA)")
    st.caption(
        "Analyse spatiale des tirs et des écrans détectés à 25 fps sur les 10 matchs Liga ACB 2025-2026 "
        "(coordonnées calibrées en mètres FIBA, panier offensif à x = -12,42 m)."
    )
    with st.expander("Comment interpréter cette vue ?", expanded=False):
        st.markdown(
            "- **Carte FIBA** : chaque marque représente un tir (cercle = réussi, croix = manqué). Les triangles bleus "
            "et lignes pointillées relient la position exacte de l'écran (25 fps) au point de tir.\n"
            "- **ΔxP (Gain causal)** : compare le `xP` du tir après écran à des tirs sans écran appariés (`k-NN` sur "
            "le contexte initial). Décomposition : **Création spatiale** (séparation générée) + **Lecture offensive** (choix du tir)."
        )

    focused = st.session_state.get("focused_possession")
    isolate_focused = False
    if focused:
        fc1, fc2, fc3 = st.columns([2.6, 1.0, 0.7])
        with fc1:
            dxp_txt = f"{focused['delta_xp']:+.3f}" if focused.get("delta_xp") is not None else "—"
            st.info(
                f"🎯 **Focus depuis Synthèse** : {focused['off_team_name']} vs {focused['def_team_name']} "
                f"(Q{focused['period']} {focused['startGameClock']:.1f}s) — Tireur : **{focused['shooter_name']}** | "
                f"`{focused['screen_subtype']}` / `{focused['screen_coverage']}` | `ΔxP = {dxp_txt}`"
            )
        with fc2:
            isolate_focused = st.checkbox("Isoler cette possession", value=False, key="exp_isolate_focus")
        with fc3:
            if st.button("Effacer focus", key="exp_clear_focus"):
                del st.session_state["focused_possession"]
                st.rerun()

    p_map, t_map = _build_lookup_maps(rosters, matches)

    # Attach screen coordinates onto shots for spatial linking
    sc_coords = df_screens[["chanceId", "frame", "x_m", "y_m"]].rename(
        columns={"frame": "screen_frame", "x_m": "screen_x_m", "y_m": "screen_y_m"}
    )
    df = df_shots.merge(sc_coords.drop_duplicates(["chanceId", "screen_frame"]), on=["chanceId", "screen_frame"], how="left")
    df["shooter_name"] = df["shooterId"].map(p_map).fillna(df["shooterId"].astype(str))
    df["screener_name"] = df["screener_id"].map(lambda x: p_map.get(int(x), str(int(x))) if pd.notna(x) else "Aucun")
    df["ball_handler_name"] = df.apply(
        lambda r: p_map.get(int(r["beneficiary_id"]), str(int(r["beneficiary_id"])))
        if pd.notna(r.get("beneficiary_id"))
        else (p_map.get(int(r["passerId"]), str(int(r["passerId"]))) if pd.notna(r.get("passerId")) else r["shooter_name"]),
        axis=1,
    )
    df["off_team_name"] = df["offTeamId"].map(t_map).fillna(df["offTeamId"].astype(str))
    df["def_team_name"] = df["defTeamId"].map(t_map).fillna(df["defTeamId"].astype(str))

    # Filters panel
    with st.expander("Filtres tactiques et contextuels", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            off_teams = ["Toutes"] + sorted(df["off_team_name"].unique().tolist())
            sel_off_team = st.selectbox("Équipe offensive", off_teams, key="exp_off_team")
            def_teams = ["Toutes"] + sorted(df["def_team_name"].unique().tolist())
            sel_def_team = st.selectbox("Équipe adverse (défense)", def_teams, key="exp_def_team")
        with c2:
            sub_df_for_players = df if sel_off_team == "Toutes" else df[df["off_team_name"] == sel_off_team]
            players_list = ["Tous"] + sorted(sub_df_for_players["shooter_name"].unique().tolist())
            sel_shooter = st.selectbox("Tireur", players_list, key="exp_shooter")
            screen_types = ["Tous"] + sorted(df["screen_subtype"].unique().tolist())
            sel_stype = st.selectbox("Type d'écran", screen_types, key="exp_stype")
        with c3:
            cov_types = ["Toutes"] + sorted(df["screen_coverage"].unique().tolist())
            sel_cov = st.selectbox("Couverture défensive", cov_types, key="exp_cov")
            roles = ["Tous"] + sorted(df["shooter_screen_role"].unique().tolist())
            sel_role = st.selectbox("Rôle du tireur sur écran", roles, key="exp_role")
        with c4:
            dist_range = st.slider("Distance au panier (m)", 0.0, 15.0, (0.0, 12.0), step=0.25, key="exp_dist")
            sc_range = st.slider("Shot clock restante (s)", 0.0, 24.0, (0.0, 24.0), step=0.5, key="exp_sc")

        c5, c6, c7, c8 = st.columns([1.8, 1.1, 1.1, 0.9])
        with c5:
            dxp_min, dxp_max = float(df["delta_xp"].min(skipna=True)), float(df["delta_xp"].max(skipna=True))
            sel_dxp = st.slider(
                "Gain ΔxP (tirs avec écran uniquement si filtré)",
                round(dxp_min, 2),
                round(dxp_max, 2),
                (round(dxp_min, 2), round(dxp_max, 2)),
                step=0.02,
                key="exp_dxp",
            )
        with c6:
            sel_phase = st.selectbox("Phase de jeu", ["Toutes", "Jeu placé uniquement", "Transition / Early Offense"], key="exp_phase")
        with c7:
            color_mode = st.selectbox("Coloration des tirs", ["Gain ΔxP", "Expected Points (xP)", "Réussite (Made/Miss)"], key="exp_color")
        with c8:
            show_links = st.checkbox("Position écran", value=True, key="exp_links")

    # Apply filters
    mask = (
        df["dist_hoop_m"].between(dist_range[0], dist_range[1])
        & (df["shot_clock"].fillna(12.0).between(sc_range[0], sc_range[1]))
    )
    if sel_off_team != "Toutes":
        mask &= df["off_team_name"] == sel_off_team
    if sel_def_team != "Toutes":
        mask &= df["def_team_name"] == sel_def_team
    if sel_shooter != "Tous":
        mask &= df["shooter_name"] == sel_shooter
    if sel_stype != "Tous":
        mask &= df["screen_subtype"] == sel_stype
    if sel_cov != "Toutes":
        mask &= df["screen_coverage"] == sel_cov
    if sel_role != "Tous":
        mask &= df["shooter_screen_role"] == sel_role
    if sel_phase == "Jeu placé uniquement" and "game_phase" in df.columns:
        mask &= df["game_phase"] == "Jeu placé"
    elif sel_phase == "Transition / Early Offense" and "game_phase" in df.columns:
        mask &= df["game_phase"] == "Transition / Early Offense"
    # Apply ΔxP range only when user narrowed it or when shot has delta_xp
    if sel_dxp[0] > round(dxp_min, 2) + 1e-4 or sel_dxp[1] < round(dxp_max, 2) - 1e-4:
        mask &= df["delta_xp"].between(sel_dxp[0], sel_dxp[1])

    df_filt = df[mask].copy()
    if isolate_focused and focused:
        df_filt = df[df["chanceId"] == focused["chanceId"]].copy()

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Tirs sélectionnés", f"{len(df_filt)}", f"{int(df_filt['has_screen'].sum())} avec écran")
    k2.metric("xP moyen", f"{df_filt['xp'].mean():.3f}" if len(df_filt) else "—")
    k3.metric("PPS réel", f"{df_filt['points_scored'].mean():.3f}" if len(df_filt) else "—")
    scr_sub = df_filt[df_filt["has_screen"]]
    k4.metric("ΔxP moyen", f"{scr_sub['delta_xp'].mean():+.3f}" if len(scr_sub) else "—")
    k5.metric(
        "Création / Lecture",
        f"{scr_sub['delta_xp_screen_creation'].mean():+.3f} / {scr_sub['delta_xp_offensive_read'].mean():+.3f}"
        if len(scr_sub)
        else "—",
    )

    col_court, col_stats = st.columns([1.25, 1.0])
    with col_court:
        fig = _plot_fiba_half_court_shots(df_filt, color_mode, show_links)
        if focused and not df_filt.empty:
            foc_rows = df_filt[df_filt["chanceId"] == focused["chanceId"]]
            if not foc_rows.empty:
                ax0 = fig.axes[0]
                ax0.scatter(
                    foc_rows["loc_x_m"],
                    foc_rows["loc_y_m"],
                    s=260,
                    facecolors="none",
                    edgecolors="#facc15",
                    linewidths=2.4,
                    zorder=8,
                )
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with col_stats:
        st.markdown("#### Décomposition $\\Delta\\text{xP}$ par couverture défensive")
        if len(scr_sub) > 0:
            cov_agg = (
                scr_sub.groupby("screen_coverage", as_index=False)
                .agg(
                    n=("id", "count"),
                    delta_screen=("delta_xp_screen_creation", "mean"),
                    delta_read=("delta_xp_offensive_read", "mean"),
                    delta_total=("delta_xp", "mean"),
                )
                .sort_values("n", ascending=False)
            )
            bar_fig = go.Figure()
            bar_fig.add_trace(go.Bar(
                name="Création spatiale (écran)",
                x=cov_agg["screen_coverage"],
                y=cov_agg["delta_screen"],
                marker_color="#38bdf8",
            ))
            bar_fig.add_trace(go.Bar(
                name="Lecture offensive",
                x=cov_agg["screen_coverage"],
                y=cov_agg["delta_read"],
                marker_color="#f59e0b",
            ))
            bar_fig.add_trace(go.Scatter(
                name="ΔxP total",
                x=cov_agg["screen_coverage"],
                y=cov_agg["delta_total"],
                mode="markers+lines",
                marker=dict(size=9, color="#22c55e"),
                line=dict(color="#22c55e", width=2),
            ))
            bar_fig.update_layout(
                barmode="relative",
                height=310,
                margin=dict(l=20, r=15, t=25, b=35),
                yaxis_title="Points attendus (ΔxP)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                template="plotly_dark",
            )
            st.plotly_chart(bar_fig, width="stretch")

            st.markdown("#### Répartition des tirs générés par couverture (100 %)")
            scr_sub = scr_sub.copy()
            scr_sub["shot_profile_bucket"] = np.where(
                scr_sub["in_paint"].astype(bool) | scr_sub["in_ra"].astype(bool),
                "Raquette / Rim",
                np.where(
                    ~scr_sub["three"].astype(bool),
                    "Mi-distance",
                    np.where(scr_sub["catchAndShoot"].fillna(False).astype(bool), "3 pts Catch & Shoot", "3 pts Off-Dribble"),
                ),
            )
            ct = pd.crosstab(scr_sub["screen_coverage"], scr_sub["shot_profile_bucket"])
            cov_totals = ct.sum(axis=1)
            ct_pct = ct.div(cov_totals, axis=0) * 100.0
            x_lbls = [f"{cov} (N={int(cov_totals[cov])})" for cov in ct_pct.index]
            bucket_colors = {
                "Raquette / Rim": "#22c55e",
                "Mi-distance": "#f59e0b",
                "3 pts Catch & Shoot": "#38bdf8",
                "3 pts Off-Dribble": "#a855f7",
            }
            stk_fig = go.Figure()
            for b_name in ["Raquette / Rim", "Mi-distance", "3 pts Catch & Shoot", "3 pts Off-Dribble"]:
                if b_name in ct_pct.columns:
                    stk_fig.add_trace(go.Bar(
                        name=b_name,
                        x=x_lbls,
                        y=ct_pct[b_name],
                        marker_color=bucket_colors[b_name],
                    ))
            stk_fig.update_layout(
                barmode="stack",
                height=260,
                margin=dict(l=20, r=15, t=20, b=35),
                yaxis_title="Part des tirs (%)",
                yaxis_range=[0, 100],
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                template="plotly_dark",
            )
            st.plotly_chart(stk_fig, width="stretch")

            col_tbl_h, col_tbl_s = st.columns([1.4, 1.0])
            with col_tbl_h:
                st.markdown("#### Top situations (tableau détaillé)")
            with col_tbl_s:
                sort_dir = st.radio(
                    "Tri ΔxP",
                    ["Décroissant (meilleures créations)", "Croissant (pires lectures)"],
                    horizontal=True,
                    key="exp_sort_dxp",
                    label_visibility="collapsed",
                )
            asc = sort_dir.startswith("Croissant")
            disp_cols = [
                "ball_handler_name", "screener_name", "shooter_name", "game_phase",
                "complexShotType", "screen_subtype", "screen_coverage",
                "shooter_screen_role", "xp", "delta_xp",
                "delta_xp_screen_creation", "delta_xp_offensive_read", "points_scored",
            ]
            disp_cols = [c for c in disp_cols if c in scr_sub.columns]
            st.dataframe(
                scr_sub[disp_cols].sort_values("delta_xp", ascending=asc).head(50).round(3),
                width="stretch",
                height=260,
            )
        else:
            st.info("Aucun tir précédé d'un écran dans la sélection actuelle.")
