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
            line_width=1.5,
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
