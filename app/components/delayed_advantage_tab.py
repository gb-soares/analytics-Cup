"""Tab 4: Delayed Advantage Tracker (Post-Screen Pass-Chain Analysis — 10 games @ 25fps)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mplbasketball import Court

from src.config import PAINT_X_MAX_M, THREE_PT_ARC_BREAK_X_M, THREE_PT_CORNER_Y_M, HALF_WIDTH_M
from src.tactical_decision import (
    DEFENSE_TYPES,
    DEF_ROLES,
    OFF_ROLES,
    PRESETS,
    SCREEN_TYPES,
    evaluate_tactical_choices,
    load_possession_snapshot,
)
from src.delayed_advantage import (
    CAT_DELAYED_1,
    CAT_DELAYED_2,
    CAT_DIRECT,
    CAT_TWO_MAN_1P,
)

CORE_CATS = [CAT_DIRECT, CAT_DELAYED_1, CAT_DELAYED_2]
CAT_COLORS = {
    CAT_DIRECT: "#38bdf8",
    CAT_TWO_MAN_1P: "#a78bfa",
    CAT_DELAYED_1: "#f59e0b",
    CAT_DELAYED_2: "#10b981",
}


@st.cache_data(show_spinner=False)
def compute_delayed_advantage_summary(
    df_delayed: pd.DataFrame,
    categories: list[str],
) -> pd.DataFrame:
    """Compute N, xP, FIBA PPS, Delta xP and its additive decomposition per delay category."""
    rows: list[dict] = []
    for cat in categories:
        sub = df_delayed[df_delayed["delay_category"] == cat]
        n = len(sub)
        if n == 0:
            rows.append({
                "Catégorie": cat,
                "N": 0,
                "N_FGA": 0,
                "xP moyen": 0.0,
                "PPS réel (FGA)": 0.0,
                "ΔxP moyen": 0.0,
                "ΔxP Création spatiale": 0.0,
                "ΔxP Lecture offensive": 0.0,
                "Part 3 pts (%)": 0.0,
                "Part Corner 3 (%)": 0.0,
                "Temps post-écran (s)": 0.0,
            })
            continue

        fga_sub = sub[sub["is_fiba_fga"].astype(bool)]
        n_fga = int(len(fga_sub))
        pps_real = float(fga_sub["points_field"].sum() / n_fga) if n_fga > 0 else 0.0
        xp_mean = float(sub["xp"].mean())
        dxp_mean = float(sub["delta_xp"].mean()) if sub["delta_xp"].notna().any() else 0.0
        dxp_scr = float(sub["delta_xp_screen_creation"].mean()) if sub["delta_xp_screen_creation"].notna().any() else 0.0
        dxp_read = float(sub["delta_xp_offensive_read"].mean()) if sub["delta_xp_offensive_read"].notna().any() else 0.0
        three_share = float(sub["is_three"].mean() * 100.0)
        corner_share = float(sub["is_corner_3"].mean() * 100.0)
        dt_mean = float(sub["dt_post_screen_s"].mean()) if sub["dt_post_screen_s"].notna().any() else 0.0

        rows.append({
            "Catégorie": cat,
            "N": n,
            "N_FGA": n_fga,
            "xP moyen": xp_mean,
            "PPS réel (FGA)": pps_real,
            "ΔxP moyen": dxp_mean,
            "ΔxP Création spatiale": dxp_scr,
            "ΔxP Lecture offensive": dxp_read,
            "Part 3 pts (%)": three_share,
            "Part Corner 3 (%)": corner_share,
            "Temps post-écran (s)": dt_mean,
        })
    return pd.DataFrame(rows)


def _plot_fiba_direct_vs_delayed_courts(
    df_direct: pd.DataFrame,
    df_delayed: pd.DataFrame,
) -> plt.Figure:
    """Side-by-side FIBA half-courts (mplbasketball, lw=1.5) highlighting corner 3s."""
    court = Court(court_type="fiba", origin="center", units="m")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), dpi=140)
    fig.patch.set_facecolor("#0f172a")

    panels = [
        (axes[0], df_direct, f"Impact Direct (0 passe) — N={len(df_direct)}"),
        (axes[1], df_delayed, f"Avantage Différé (1–2 passes / Renversement) — N={len(df_delayed)}"),
    ]

    for ax, sub, title in panels:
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
        ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold", pad=8)

        # Highlight both FIBA corner-3 zones subtly
        for y_sign in (1.0, -1.0):
            y0 = THREE_PT_CORNER_Y_M if y_sign > 0 else -HALF_WIDTH_M
            rect = Rectangle(
                (-14.0, y0),
                THREE_PT_ARC_BREAK_X_M - (-14.0),
                HALF_WIDTH_M - THREE_PT_CORNER_Y_M,
                facecolor="#f59e0b",
                alpha=0.12,
                edgecolor="#f59e0b",
                linewidth=1.0,
                linestyle="--",
                zorder=1,
            )
            ax.add_patch(rect)

        if sub.empty:
            ax.text(-7.0, 0.0, "Aucun tir", color="#94a3b8", ha="center", va="center", fontsize=11)
            continue

        is_c3 = sub["is_corner_3"].astype(bool)
        made = sub["outcome"].astype(bool)

        # Non-corner shots
        non_c3 = sub[~is_c3]
        if not non_c3.empty:
            m_nc = non_c3["outcome"].astype(bool)
            ax.scatter(
                non_c3.loc[m_nc, "loc_x_m"], non_c3.loc[m_nc, "loc_y_m"],
                c="#38bdf8", marker="o", s=46, edgecolors="#ffffff", linewidths=0.6, alpha=0.85, zorder=4,
            )
            ax.scatter(
                non_c3.loc[~m_nc, "loc_x_m"], non_c3.loc[~m_nc, "loc_y_m"],
                c="#64748b", marker="x", s=40, linewidths=1.3, alpha=0.75, zorder=3,
            )

        # Corner 3s highlighted in gold/amber
        c3 = sub[is_c3]
        if not c3.empty:
            m_c3 = c3["outcome"].astype(bool)
            ax.scatter(
                c3.loc[m_c3, "loc_x_m"], c3.loc[m_c3, "loc_y_m"],
                c="#fbbf24", marker="*", s=160, edgecolors="#ffffff", linewidths=0.8, alpha=0.98, zorder=6,
            )
            ax.scatter(
                c3.loc[~m_c3, "loc_x_m"], c3.loc[~m_c3, "loc_y_m"],
                c="#f97316", marker="*", s=135, edgecolors="#0f172a", linewidths=0.8, alpha=0.85, zorder=5,
            )

        c3_share = float(is_c3.mean() * 100.0)
        c3_fga = c3[c3["is_fiba_fga"].astype(bool)]
        c3_pps = float(c3_fga["points_field"].sum() / len(c3_fga)) if len(c3_fga) else 0.0
        ax.text(
            -0.3, -7.5,
            f"Corner 3 : {int(is_c3.sum())} tirs ({c3_share:.1f}%) | PPS {c3_pps:.2f}",
            color="#fbbf24", fontsize=9, fontweight="bold", ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor="#f59e0b", alpha=0.85),
        )

    handles = [
        Line2D([0], [0], marker="o", color="w", label="Tir standard réussi", markerfacecolor="#38bdf8", markersize=7, linestyle="None"),
        Line2D([0], [0], marker="x", color="#94a3b8", label="Tir standard manqué", markersize=7, linestyle="None"),
        Line2D([0], [0], marker="*", color="w", label="Corner 3 réussi", markerfacecolor="#fbbf24", markersize=11, linestyle="None"),
        Line2D([0], [0], marker="*", color="w", label="Corner 3 manqué", markerfacecolor="#f97316", markersize=11, linestyle="None"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=4, frameon=False,
        labelcolor="#f8fafc", fontsize=9.5, bbox_to_anchor=(0.5, -0.01),
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    return fig


def render_delayed_advantage_tab(df_delayed: pd.DataFrame) -> None:
    """Render Tab 4 UI."""
    st.subheader("Traceur d'avantage différé (Chaîne de passes post-écran — 10 matchs 25 fps)")
    st.caption(
        "Mesure l'impact des écrans exploités directement (0 passe ≤ 4.0s) vs après décalage par la passe "
        "(1 passe vers un 3e joueur ≤ 5.0s, ou 2 passes de renversement ≤ 6.5s). "
        "Chaînage reconstruit chronologiquement via `passes` + `touches` (sans `passes.toReceiverId`), "
        "et `PPS` calculé sur les FGA FIBA (`shots` hors fautes manquées + `free_throws`)."
    )
    with st.expander("Comment interpréter cette vue ?", expanded=False):
        st.markdown(
            "- **Direct (0 passe) vs Différé (1–2 passes)** : un écran crée souvent un avantage qui ne se concrétise qu'après "
            "une rotation défensive et une ou deux passes de renversement (*Corner 3*).\n"
            "- **Lecture des métriques** : comparez l'intention tactique (`xP`, `ΔxP`) à la conversion réelle (`PPS réel` sur FGA FIBA) "
            "pour repérer les chaînes de passes qui génèrent les tirs les plus ouverts."
        )

    f1, f2, f3 = st.columns([1.2, 1.2, 1.0])
    with f1:
        subtypes = sorted(df_delayed[df_delayed["screen_subtype"] != "no_screen"]["screen_subtype"].dropna().unique().tolist())
        sel_subtypes = st.multiselect("Type d'écran", options=subtypes, default=subtypes, key="tab4_subtypes")
    with f2:
        coverages = sorted(df_delayed[df_delayed["screen_coverage"] != "none"]["screen_coverage"].dropna().unique().tolist())
        sel_cov = st.multiselect("Couverture défensive adverse", options=coverages, default=coverages, key="tab4_cov")
    with f3:
        include_duo_1p = st.checkbox("Inclure 'Action Duo (1 passe Porteur/Poseur)'", value=False, key="tab4_duo1p")

    cats = [CAT_DIRECT, CAT_TWO_MAN_1P, CAT_DELAYED_1, CAT_DELAYED_2] if include_duo_1p else CORE_CATS
    filt = df_delayed[
        df_delayed["screen_subtype"].isin(sel_subtypes)
        & df_delayed["screen_coverage"].isin(sel_cov)
        & df_delayed["delay_category"].isin(cats)
    ].copy()

    summary = compute_delayed_advantage_summary(filt, cats)

    # Top KPI row
    kpi_cols = st.columns(len(cats))
    for i, row in summary.iterrows():
        with kpi_cols[i]:
            st.metric(
                label=row["Catégorie"].replace("Avantage Différé ", "Différé "),
                value=f"xP {row['xP moyen']:.3f} | N={int(row['N'])}",
                delta=f"ΔxP {row['ΔxP moyen']:+.3f} (PPS {row['PPS réel (FGA)']:.3f})",
            )

    # Comparateur d'efficacité
    c_left, c_right = st.columns(2)
    with c_left:
        fig_eff = go.Figure()
        fig_eff.add_trace(go.Bar(
            name="xP moyen", x=summary["Catégorie"], y=summary["xP moyen"],
            marker_color="#38bdf8", text=summary["xP moyen"].round(3), textposition="outside",
        ))
        fig_eff.add_trace(go.Bar(
            name="PPS réel (FGA FIBA)", x=summary["Catégorie"], y=summary["PPS réel (FGA)"],
            marker_color="#10b981", text=summary["PPS réel (FGA)"].round(3), textposition="outside",
        ))
        fig_eff.update_layout(
            title="Efficacité : xP moyen vs PPS réel (FGA FIBA)",
            barmode="group",
            template="plotly_dark",
            height=400,
            yaxis_title="Points / Tir",
            margin=dict(l=20, r=20, t=50, b=40),
        )
        st.plotly_chart(fig_eff, use_container_width=True)

    with c_right:
        fig_dec = go.Figure()
        fig_dec.add_trace(go.Bar(
            name="Création spatiale (ΔxP_screen)",
            x=summary["Catégorie"], y=summary["ΔxP Création spatiale"],
            marker_color="#6366f1",
        ))
        fig_dec.add_trace(go.Bar(
            name="Lecture offensive (ΔxP_read)",
            x=summary["Catégorie"], y=summary["ΔxP Lecture offensive"],
            marker_color="#f59e0b",
        ))
        fig_dec.add_trace(go.Scatter(
            name="ΔxP total",
            x=summary["Catégorie"], y=summary["ΔxP moyen"],
            mode="markers+text",
            marker=dict(color="#f8fafc", size=10, symbol="diamond"),
            text=[f"{v:+.3f}" for v in summary["ΔxP moyen"]],
            textposition="top center",
        ))
        fig_dec.update_layout(
            title="Décomposition du ΔxP (Création spatiale vs Lecture offensive)",
            barmode="relative",
            template="plotly_dark",
            height=400,
            yaxis_title="Gain ΔxP (pts/tir)",
            margin=dict(l=20, r=20, t=50, b=40),
        )
        st.plotly_chart(fig_dec, use_container_width=True)

    st.dataframe(
        summary.style.format({
            "xP moyen": "{:.3f}",
            "PPS réel (FGA)": "{:.3f}",
            "ΔxP moyen": "{:+.4f}",
            "ΔxP Création spatiale": "{:+.4f}",
            "ΔxP Lecture offensive": "{:+.4f}",
            "Part 3 pts (%)": "{:.1f}%",
            "Part Corner 3 (%)": "{:.1f}%",
            "Temps post-écran (s)": "{:.2f}s",
        }),
        use_container_width=True,
        hide_index=True,
    )

    # Cartographie des zones de finition (Direct vs Renversement 1-2 passes)
    st.markdown("### Cartographie des zones de finition : Direct vs Renversement (Corner 3)")
    df_direct = filt[filt["delay_category"] == CAT_DIRECT]
    df_rev = filt[filt["delay_category"].isin([CAT_DELAYED_1, CAT_DELAYED_2])]
    fig_court = _plot_fiba_direct_vs_delayed_courts(df_direct, df_rev)
    st.pyplot(fig_court, use_container_width=True)
    plt.close(fig_court)

    st.markdown("---")
    _render_tactical_decision_tool(df_delayed)


def _plot_tactical_decision_court(
    off_players: dict[str, tuple[float, float]],
    def_players: dict[str, tuple[float, float]],
    xp_by_role: dict[str, float],
    summary: dict,
    screen_type: str,
    defense_type: str,
) -> plt.Figure:
    """Plot FIBA half-court with 5 attackers, 5 defenders, xP per option, and recommended path."""
    best_role = summary["best_role"]
    action_type = summary["best_action_type"]
    relay_role = summary.get("best_relay")
    end_xy = summary.get("best_end_xy", off_players[best_role])

    court = Court(court_type="fiba", origin="center", units="m")
    fig, ax = plt.subplots(figsize=(8.8, 6.2), dpi=130)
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
    ax.set_title(
        f"Situation : {screen_type} vs {defense_type} — {summary['best_option']}",
        color="#f8fafc",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )

    # Screen link between Porteur and Poseur
    px, py = off_players["Porteur"]
    sx, sy = off_players["Poseur"]
    ax.plot([px, sx], [py, sy], color="#fbbf24", linestyle="--", linewidth=1.6, alpha=0.8, zorder=3)

    # Recommended action trajectory
    if action_type == "2p" and relay_role:
        rx, ry = off_players[relay_role]
        tx, ty = off_players[best_role]
        ax.annotate("", xy=(rx, ry), xytext=(px, py),
                    arrowprops=dict(arrowstyle="->", color="#22c55e", lw=2.4, shrinkA=10, shrinkB=10), zorder=4)
        ax.annotate("", xy=(tx, ty), xytext=(rx, ry),
                    arrowprops=dict(arrowstyle="->", color="#22c55e", lw=2.4, shrinkA=10, shrinkB=10), zorder=4)
    elif action_type == "drive":
        tx, ty = off_players[best_role]
        ex, ey = end_xy
        ax.annotate("", xy=(tx, ty), xytext=(px, py),
                    arrowprops=dict(arrowstyle="->", color="#22c55e", lw=2.4, shrinkA=10, shrinkB=10), zorder=4)
        ax.annotate("", xy=(ex, ey), xytext=(tx, ty),
                    arrowprops=dict(arrowstyle="->", color="#f97316", lw=2.4, ls="--", shrinkA=8, shrinkB=6), zorder=4)
    elif action_type == "roll":
        ex, ey = end_xy
        ax.annotate("", xy=(ex, ey), xytext=(px, py),
                    arrowprops=dict(arrowstyle="->", color="#22c55e", lw=2.4, shrinkA=10, shrinkB=6), zorder=4)
        ax.annotate("", xy=(ex, ey), xytext=(sx, sy),
                    arrowprops=dict(arrowstyle="->", color="#f97316", lw=2.0, ls="--", shrinkA=8, shrinkB=6), zorder=4)
    elif best_role != "Porteur":
        tx, ty = off_players[best_role]
        ax.annotate("", xy=(tx, ty), xytext=(px, py),
                    arrowprops=dict(arrowstyle="->", color="#22c55e", lw=2.6, shrinkA=10, shrinkB=10), zorder=4)

    # Plot offensive players with xP labels
    for role in OFF_ROLES:
        ox, oy = off_players[role]
        is_best = role == best_role
        xp_val = xp_by_role.get(role, 0.0)
        ax.scatter(
            [ox], [oy],
            s=190 if is_best else 135,
            c="#22c55e" if is_best else "#38bdf8",
            edgecolors="#f8fafc",
            linewidths=1.8 if is_best else 1.0,
            zorder=5,
        )
        ax.text(
            ox, oy + 0.42,
            f"{role}\nxP={xp_val:.2f}",
            color="#f8fafc",
            fontsize=8.2,
            fontweight="bold" if is_best else "normal",
            ha="center",
            va="bottom",
            zorder=6,
        )

    # Plot defenders
    for role in DEF_ROLES:
        dx, dy = def_players[role]
        ax.scatter(
            [dx], [dy],
            s=115,
            c="#f43f5e",
            marker="X",
            edgecolors="#0f172a",
            linewidths=0.6,
            zorder=5,
        )

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Attaquant", markerfacecolor="#38bdf8", markersize=8, linestyle="None"),
        Line2D([0], [0], marker="o", color="w", label="Meilleur choix", markerfacecolor="#22c55e", markersize=9, linestyle="None"),
        Line2D([0], [0], marker="X", color="w", label="Défenseur", markerfacecolor="#f43f5e", markersize=8, linestyle="None"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
    fig.tight_layout()
    return fig


def _render_tactical_decision_tool(df_delayed: pd.DataFrame) -> None:
    """Interactive post-screen tactical decision advisor (presets or 25fps possession + free adjustment)."""
    st.subheader("🎯 Outil de Décision Tactique : Meilleur choix après écran")
    st.markdown(
        "Chargez un **préset tactique** ou une **vraie possession 25 fps**, ajustez librement les positions `(x, y)` "
        "et obtenez le **meilleur choix statistique** combinant le modèle spatial `xP`, le couloir de passe et l'historique `(écran × défense)`."
    )

    c_src, c_scr, c_def, c_clk = st.columns([1.3, 1.0, 1.0, 0.8])
    with c_src:
        src_mode = st.radio(
            "Point de départ",
            options=["Préset tactique", "Possession réelle 25 fps"],
            horizontal=True,
            key="td_src_mode",
        )
    with c_scr:
        sel_screen = st.selectbox("Type d'écran", SCREEN_TYPES, key="td_screen_type")
    with c_def:
        sel_defense = st.selectbox("Type de défense", DEFENSE_TYPES, key="td_defense_type")
    with c_clk:
        shot_clock = st.slider("Horloge (s)", min_value=2, max_value=24, value=12, key="td_shot_clock")

    # Determine base coordinates from preset or real 25fps possession
    if src_mode == "Préset tactique":
        preset_name = st.selectbox("Choisir un préset", list(PRESETS.keys()), key="td_preset_name")
        base_sig = f"preset:{preset_name}"
        base_coords = PRESETS[preset_name]
    else:
        screened_poss = df_delayed[
            df_delayed["has_screen"].astype(bool) & df_delayed["screen_frame"].notna()
        ].copy()
        if screened_poss.empty:
            st.warning("Aucune possession 25 fps avec écran disponible.")
            base_sig = "preset:5-Out PnR Haut"
            base_coords = PRESETS["5-Out PnR Haut"]
        else:
            screened_poss["label"] = (
                "Match " + screened_poss["gameId"].astype(str)
                + " | " + screened_poss["screen_subtype"].astype(str)
                + " vs " + screened_poss["screen_coverage"].astype(str)
                + " | ΔxP=" + screened_poss["delta_xp"].map(lambda v: f"{v:+.3f}")
            )
            sel_label = st.selectbox(
                "Charger une possession réelle (frame de l'écran)",
                screened_poss["label"].head(60).tolist(),
                key="td_real_poss",
            )
            row = screened_poss[screened_poss["label"] == sel_label].iloc[0]
            base_sig = f"real:{int(row['gameId'])}:{int(row['screen_frame'])}"
            snap = load_possession_snapshot(
                game_id=int(row["gameId"]),
                screen_frame=int(row["screen_frame"]),
                off_team_id=int(row["offTeamId"]),
                screener_id=row.get("screener_id", np.nan),
                beneficiary_id=row.get("beneficiary_id", np.nan),
            )
            base_coords = snap if snap is not None else PRESETS["5-Out PnR Haut"]

    # Sync widget state when base preset/possession changes
    if st.session_state.get("td_loaded_sig") != base_sig:
        for role, (x_v, y_v) in base_coords["off"].items():
            st.session_state[f"td_off_x_{role}"] = float(x_v)
            st.session_state[f"td_off_y_{role}"] = float(y_v)
        for role, (x_v, y_v) in base_coords["def"].items():
            st.session_state[f"td_def_x_{role}"] = float(x_v)
            st.session_state[f"td_def_y_{role}"] = float(y_v)
        st.session_state["td_loaded_sig"] = base_sig

    with st.expander("Ajuster librement les positions des 10 joueurs (mètres FIBA)", expanded=False):
        col_o, col_d = st.columns(2)
        with col_o:
            st.markdown("**Attaquants (`x ∈ [-13.8, -0.2]`, `y ∈ [-7.3, 7.3]`)**")
            for role in OFF_ROLES:
                c1, c2 = st.columns(2)
                c1.slider(f"{role} X", -13.8, -0.2, step=0.2, key=f"td_off_x_{role}")
                c2.slider(f"{role} Y", -7.3, 7.3, step=0.2, key=f"td_off_y_{role}")
        with col_d:
            st.markdown("**Défenseurs (`x ∈ [-13.8, -0.2]`, `y ∈ [-7.3, 7.3]`)**")
            for role in DEF_ROLES:
                c1, c2 = st.columns(2)
                c1.slider(f"{role} X", -13.8, -0.2, step=0.2, key=f"td_def_x_{role}")
                c2.slider(f"{role} Y", -7.3, 7.3, step=0.2, key=f"td_def_y_{role}")

    off_players = {
        role: (float(st.session_state[f"td_off_x_{role}"]), float(st.session_state[f"td_off_y_{role}"]))
        for role in OFF_ROLES
    }
    def_players = {
        role: (float(st.session_state[f"td_def_x_{role}"]), float(st.session_state[f"td_def_y_{role}"]))
        for role in DEF_ROLES
    }

    df_ranked, summary = evaluate_tactical_choices(
        off_players=off_players,
        def_players=def_players,
        screen_type=sel_screen,
        defense_type=sel_defense,
        shot_clock=float(shot_clock),
        df_delayed=df_delayed,
    )

    st.success(
        f"**Meilleur choix statistique : {summary['best_option']}** — "
        f"Score tactique `{summary['best_score']:.3f}` | `xP géométrique = {summary['best_xp']:.3f}` pts/tir "
        f"(référence 2 passes / renversement sur {sel_screen} × {sel_defense} : `ΔxP = {summary['delayed_2p_dxp']:+.4f}`, `N = {summary['delayed_2p_n']}`)."
    )

    c_map, c_tbl = st.columns([1.15, 1.0])
    with c_map:
        fig_td = _plot_tactical_decision_court(
            off_players=off_players,
            def_players=def_players,
            xp_by_role=summary["xp_by_role"],
            summary=summary,
            screen_type=sel_screen,
            defense_type=sel_defense,
        )
        st.pyplot(fig_td, use_container_width=True)
        plt.close(fig_td)

    with c_tbl:
        st.markdown("**Classement comparatif (0, 1 passe C&S / Roll / Drive, 2 passes)**")
        disp_cols = [c for c in df_ranked.columns if c not in ("role", "action_type", "relay_role", "end_xy")]
        st.dataframe(
            df_ranked[disp_cols].style.format({
                "xP géométrique": "{:.3f}",
                "Faisabilité passe": "{:.2f}",
                "Couloir déf. (m)": "{:.2f}",
                "ΔxP hist. (écran×déf.)": "{:+.4f}",
                "Score tactique": "{:.3f}",
            }, na_rep="—"),
            use_container_width=True,
            hide_index=True,
        )
