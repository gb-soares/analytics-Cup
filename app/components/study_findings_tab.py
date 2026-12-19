"""Tab 1: Editorial Overview — Pure Spatial xP, Comparative Inference & Delayed Advantage."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mplbasketball import Court

from app.theme import (
    AMBER,
    BG_CARD,
    BORDER,
    COURT_LINE,
    INK,
    INK_MUTED,
    INK_SECONDARY,
    ORANGE,
    ORANGE_BORDER,
    ORANGE_CREAM,
    SLATE,
    TEAL,
    apply_editorial_plotly_layout,
    draw_editorial_fiba_court,
    render_kpi_card,
    render_model_benchmark_table,
    render_takeaway_banner,
)
from src.config import HALF_WIDTH_M, THREE_PT_ARC_BREAK_X_M, THREE_PT_CORNER_Y_M
from src.delayed_advantage import (
    CAT_DELAYED_1,
    CAT_DELAYED_2,
    CAT_DIRECT,
    CORE_DELAY_CATS,
    compute_delay_profile_summary,
)


def _plot_editorial_court_heatmap(df_delayed: pd.DataFrame) -> plt.Figure:
    """Compact vertical-down FIBA half-court showing real post-screen zone volumes (∝ N) and mean xP."""
    court = Court(court_type="fiba", origin="center", units="m")
    fig, ax = plt.subplots(figsize=(6.2, 4.1), dpi=150)
    fig.patch.set_facecolor(BG_CARD)
    ax.set_facecolor(BG_CARD)
    court.draw(
        ax=ax,
        orientation="vd",
        court_color="#F8FAFC",
        paint_color="#EEF2F7",
        line_color=COURT_LINE,
        line_width=0.055,
    )
    ax.set_xlim(-7.95, 7.95)
    ax.set_ylim(-14.35, -3.35)
    ax.set_aspect("equal")
    ax.axis("off")

    scr = df_delayed[df_delayed["has_screen"].astype(bool)].copy() if "has_screen" in df_delayed.columns else df_delayed
    if "in_half_court" in scr.columns:
        scr = scr[scr["in_half_court"].astype(bool)]

    if not scr.empty:
        # Transform from horizontal-left (hoop at (-12.42, 0)) -> vertical-down (hoop at (0, -12.42))
        x_vd = -scr["loc_y_m"].to_numpy(dtype=float)
        y_vd = scr["loc_x_m"].to_numpy(dtype=float)
        scr = scr.copy()
        scr["_x_vd"] = x_vd
        scr["_y_vd"] = y_vd

        # Faint scatter of actual post-screen shot locations
        ax.scatter(x_vd, y_vd, s=11, c="#FB923C", alpha=0.16, edgecolors="none", zorder=2)

        # Zone display config: (fiba_zone_key, short_label, dx_label, dy_label, ha, va)
        zone_specs = [
            ("restricted_area", "Rim / RA", 0.0, 2.05, "center", "bottom"),
            ("mid_range", "Mid-Range", 0.0, 0.95, "center", "bottom"),
            ("top_3", "Top 3", 0.0, 0.92, "center", "bottom"),
            ("wing_3_left", "Wing L", -1.25, 0.95, "center", "bottom"),
            ("wing_3_right", "Wing R", 1.25, 0.95, "center", "bottom"),
            ("corner_3_left", "Corner L", 0.25, 1.35, "left", "bottom"),
            ("corner_3_right", "Corner R", -0.25, 1.35, "right", "bottom"),
        ]
        if "fiba_zone" in scr.columns:
            for z_key, z_lbl, dx, dy, ha, va in zone_specs:
                sub_z = scr[scr["fiba_zone"] == z_key]
                n_z = len(sub_z)
                if n_z < 15:
                    continue
                cx = float(sub_z["_x_vd"].median())
                cy = float(sub_z["_y_vd"].median())
                mean_xp = float(sub_z["xp"].mean())
                # Area strictly proportional to observed shot volume N
                area = min(760.0, 60.0 + 2.4 * n_z)
                ax.scatter([cx], [cy], s=area * 1.45, c="#FB923C", alpha=0.18, edgecolors="none", zorder=3)
                ax.scatter([cx], [cy], s=area, c=ORANGE, alpha=0.80, edgecolors="#FFFFFF", linewidths=1.1, zorder=4)

                lx = float(np.clip(cx + dx, -7.55, 7.55))
                ly = float(np.clip(cy + dy, -13.6, -4.05))
                ax.annotate(
                    f"{z_lbl}\nxP {mean_xp:.2f} · N={n_z}",
                    xy=(cx, cy),
                    xytext=(lx, ly),
                    fontsize=6.9,
                    fontweight="bold",
                    color=INK,
                    ha=ha,
                    va=va,
                    linespacing=1.22,
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=BORDER, linewidth=0.75, alpha=0.94),
                    arrowprops=dict(arrowstyle="-", color=COURT_LINE, lw=0.7, shrinkA=1, shrinkB=5),
                    zorder=6,
                )

    ax.text(
        -7.2, -3.65,
        "Bubble area ∝ shot volume (N)",
        fontsize=6.8,
        color=INK_MUTED,
        ha="left",
        va="top",
        style="italic",
    )
    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    return fig


def _plot_fiba_direct_vs_delayed_courts(
    df_direct: pd.DataFrame,
    df_delayed: pd.DataFrame,
) -> plt.Figure:
    """Side-by-side light editorial FIBA half-courts comparing Direct (0p) vs Delayed (1–2p)."""
    court = Court(court_type="fiba", origin="center", units="m")
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), dpi=135)
    fig.patch.set_facecolor(BG_CARD)

    panels = [
        (axes[0], df_direct, f"Direct (0 passes) — N={len(df_direct)}"),
        (axes[1], df_delayed, f"Delayed (1–2 passes / Kickout & Swing) — N={len(df_delayed)}"),
    ]

    for ax, sub, title in panels:
        ax.set_facecolor(BG_CARD)
        draw_editorial_fiba_court(ax, court)
        ax.set_xlim(-14.6, 0.8)
        ax.set_ylim(-8.1, 8.1)
        ax.set_title(title, color=INK, fontsize=11, fontweight="bold", pad=8, family="serif")

        for y_sign in (1.0, -1.0):
            y0 = THREE_PT_CORNER_Y_M if y_sign > 0 else -HALF_WIDTH_M
            ax.add_patch(Rectangle(
                (-14.0, y0),
                THREE_PT_ARC_BREAK_X_M - (-14.0),
                HALF_WIDTH_M - THREE_PT_CORNER_Y_M,
                facecolor="#FFF7ED",
                alpha=0.85,
                edgecolor=ORANGE,
                linewidth=1.0,
                linestyle="--",
                zorder=1,
            ))

        if sub.empty:
            ax.text(-7.0, 0.0, "No shots", color=INK_MUTED, ha="center", va="center", fontsize=11)
            continue

        is_c3 = sub["is_corner_3"].astype(bool)
        non_c3 = sub[~is_c3]
        if not non_c3.empty:
            m_nc = non_c3["outcome"].fillna(False).astype(bool)
            ax.scatter(non_c3.loc[m_nc, "loc_x_m"], non_c3.loc[m_nc, "loc_y_m"], c=SLATE, marker="o", s=38, edgecolors="#FFFFFF", linewidths=0.55, alpha=0.82, zorder=4)
            ax.scatter(non_c3.loc[~m_nc, "loc_x_m"], non_c3.loc[~m_nc, "loc_y_m"], c=COURT_LINE, marker="x", s=34, linewidths=1.15, alpha=0.72, zorder=3)

        c3 = sub[is_c3]
        if not c3.empty:
            m_c3 = c3["outcome"].fillna(False).astype(bool)
            ax.scatter(c3.loc[m_c3, "loc_x_m"], c3.loc[m_c3, "loc_y_m"], c=ORANGE, marker="*", s=150, edgecolors="#FFFFFF", linewidths=0.7, alpha=0.98, zorder=6)
            ax.scatter(c3.loc[~m_c3, "loc_x_m"], c3.loc[~m_c3, "loc_y_m"], c=AMBER, marker="*", s=120, edgecolors=INK, linewidths=0.55, alpha=0.85, zorder=5)

        c3_share = float(is_c3.mean() * 100.0)
        c3_fga = c3[c3["is_fiba_fga"].astype(bool)]
        c3_pps = float(c3_fga["points_field"].sum() / len(c3_fga)) if len(c3_fga) else 0.0
        ax.text(
            -0.3, -7.5,
            f"Corner 3: {int(is_c3.sum())} ({c3_share:.1f}%) · PPS {c3_pps:.2f}",
            color=ORANGE, fontsize=8.8, fontweight="bold", ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.32", facecolor=ORANGE_CREAM, edgecolor=ORANGE_BORDER, alpha=0.95),
        )

    handles = [
        Line2D([0], [0], marker="o", color="none", label="Standard make", markerfacecolor=SLATE, markersize=7),
        Line2D([0], [0], marker="x", color=COURT_LINE, label="Standard miss", markersize=7, linestyle="None"),
        Line2D([0], [0], marker="*", color="none", label="Corner 3 make", markerfacecolor=ORANGE, markersize=11),
        Line2D([0], [0], marker="*", color="none", label="Corner 3 miss", markerfacecolor=AMBER, markeredgecolor=INK, markersize=10),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, labelcolor=INK_SECONDARY, fontsize=9.2, bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    return fig


def render_study_findings_tab(
    df_delayed: pd.DataFrame,
    xp_metrics: dict,
    causal_report: dict,
    detector_eval: dict,
    df_screens: pd.DataFrame | None = None,
) -> None:
    """Render Tab 1 in the editorial light sports-analytics design language."""
    # Core takeaway banner
    render_takeaway_banner(
        lead="Core Takeaway:",
        body=(
            "In half-court Liga ACB play, screens reliably generate +10 to +17 cm of defender separation vs. matched controls, "
            "not automatic shot quality on direct pull-ups. The highest-value looks arrive after the pass—via Two-Man Roll/Pop "
            "actions and 2-Pass Swings—while 10-game actual PPS remains noisy."
        ),
    )

    # Extract verified metrics safely
    base_m = xp_metrics.get("baseline_dist_3pt", {}) if xp_metrics else {}
    lgb_m = xp_metrics.get("lgbm_only", {}) if xp_metrics else {}
    lr_m = xp_metrics.get("logreg_only", {}) if xp_metrics else {}
    sc_m = xp_metrics.get("skillcorner_sq_reference", {}) if xp_metrics else {}
    hc_det = causal_report.get("half_court_25fps", {}) if causal_report else {}
    hc_gt = causal_report.get("half_court_official_gt", {}) if causal_report else {}
    diag = causal_report.get("matching_diagnostics", {}) if causal_report else {}
    placebo = causal_report.get("placebo_within_match", {}) if causal_report else {}
    det_gt_ag = causal_report.get("detector_vs_official_gt_shot_level", {}) if causal_report else {}

    # Top 4 editorial KPI cards
    ens_auc = float(xp_metrics.get("oof_roc_auc", 0.0)) if xp_metrics else 0.0
    base_auc = float(base_m.get("roc_auc", 0.0)) if base_m else 0.0
    auc_diff = ens_auc - base_auc
    auc_pct_gain = (auc_diff / base_auc * 100.0) if base_auc > 0 else 0.0

    ens_brier = float(xp_metrics.get("oof_brier", 0.0)) if xp_metrics else 0.0
    base_brier = float(base_m.get("brier", 0.0)) if base_m else 0.0
    brier_diff = ens_brier - base_brier

    dr_att = float(causal_report.get("overall_mean_delta_xp", 0.0)) if causal_report else 0.0
    dr_ci = causal_report.get("overall_delta_xp_ci95", [0.0, 0.0]) if causal_report else [0.0, 0.0]
    sc_corr = float(xp_metrics.get("corr_with_skillcorner_shotQuality") or 0.0) if xp_metrics else 0.0
    pps_s = float(causal_report.get("overall_actual_pps_screen_fga", 0.0)) if causal_report else 0.0
    pps_c = float(causal_report.get("overall_actual_pps_ctrl_fga", 0.0)) if causal_report else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            title="Shot Make Prediction (ROC-AUC)",
            value=f"{ens_auc:.4f}",
            delta_text=f"{auc_diff:+.4f} vs. baseline",
            pill_text=f"{auc_pct_gain:+.1f}%",
            pill_tone="pos",
            progress_pct=((ens_auc - 0.50) / 0.25) * 100.0,
            footnote="Pure spatial model · 5-fold match CV",
        )
    with k2:
        render_kpi_card(
            title="Probability Accuracy (Brier)",
            value=f"{ens_brier:.4f}",
            delta_text=f"{brier_diff:+.4f} vs. baseline",
            pill_text="Better" if brier_diff < 0 else "Higher",
            pill_tone="pos" if brier_diff < 0 else "amber",
            progress_pct=max(0.0, min(100.0, (0.28 - ens_brier) / 0.08 * 100.0)),
            footnote="Lower is better · Well-calibrated",
        )
    with k3:
        render_kpi_card(
            title="Screen Shot-Quality Lift (ΔxP)",
            value=f"{dr_att:+.4f}",
            delta_text=f"pts/shot · 95% CI [{dr_ci[0]:+.3f}, {dr_ci[1]:+.3f}]",
            progress_pct=min(100.0, max(10.0, dr_att / 0.08 * 100.0)),
            footnote=f"Half-court vs. matched controls · Placebo {placebo.get('placebo_dr_mean', 0):+.4f}",
        )
    with k4:
        render_kpi_card(
            title="Agreement with SkillCorner SQ",
            value=f"{sc_corr:.4f}",
            delta_text="Correlation r (17 spatial features)",
            progress_pct=sc_corr * 100.0,
            footnote=f"Actual FIBA PPS: {pps_s:.3f} (screened) vs. {pps_c:.3f}",
        )

    # Main 2-column editorial row matching the uploaded DA
    col_tbl, col_court = st.columns([1.62, 1.0], gap="large")

    with col_tbl:
        if xp_metrics:
            model_rows = [
                {
                    "model": "Pure Spatial Ensemble (50/50)",
                    "auc": xp_metrics.get("oof_roc_auc"),
                    "brier": xp_metrics.get("oof_brier"),
                    "logloss": xp_metrics.get("oof_logloss"),
                    "note": f"Primary model · r = {xp_metrics.get('corr_with_skillcorner_shotQuality', '—')} vs. SC SQ",
                    "highlight": True,
                },
                {
                    "model": "Pure Spatial LightGBM (17 feats)",
                    "auc": lgb_m.get("roc_auc"),
                    "brier": lgb_m.get("brier"),
                    "logloss": lgb_m.get("logloss"),
                    "note": "Tree model, no mediators",
                },
                {
                    "model": "Pure Spatial L2 LogReg (17 feats)",
                    "auc": lr_m.get("roc_auc"),
                    "brier": lr_m.get("brier"),
                    "logloss": lr_m.get("logloss"),
                    "note": "Linear model, no mediators",
                },
                {
                    "model": "Baseline: Distance + 3pt (LogReg)",
                    "auc": base_m.get("roc_auc"),
                    "brier": base_m.get("brier"),
                    "logloss": base_m.get("logloss"),
                    "note": "Simple geometric benchmark",
                },
                {
                    "model": "Reference: SkillCorner shotQuality",
                    "auc": sc_m.get("roc_auc"),
                    "brier": sc_m.get("brier"),
                    "logloss": None,
                    "note": f"Proprietary benchmark (N={sc_m.get('n', '—')})",
                },
            ]
            render_model_benchmark_table(
                title="1. Model Performance vs. Baselines",
                subtitle="No shooter IDs · No post-action mediators (dribbles, release time, C&S) · Naturally calibrated 50/50 blend.",
                rows=model_rows,
            )

    with col_court:
        sep_25 = hc_det.get("mechanisms", {}).get("closest_def_dist_m", {}).get("dr_att", 0.0)
        sep_gt = hc_gt.get("closest_def_dist_m", {}).get("dr_att", 0.0)
        n_scr_tot = int(len(df_screens)) if df_screens is not None else 0
        on_pct = (
            float((df_screens["screen_family"] == "on_ball").mean() * 100.0)
            if (df_screens is not None and not df_screens.empty and "screen_family" in df_screens.columns)
            else 0.0
        )
        off_pct = 100.0 - on_pct if n_scr_tot > 0 else 0.0

        n_scr_hc = int(df_delayed[df_delayed["has_screen"].astype(bool) & df_delayed["in_half_court"].astype(bool)].shape[0]) if ("has_screen" in df_delayed.columns and "in_half_court" in df_delayed.columns) else 0
        with st.container(border=True):
            st.markdown(
                f'<div class="ps-card-title">2. Post-Screen Shot Zones & Separation</div>'
                f'<div class="ps-card-sub" style="margin-bottom:0.35rem;">{n_scr_hc} half-court screened shots · bubble area ∝ volume (N), labeled with mean Spatial xP.</div>',
                unsafe_allow_html=True,
            )
            fig_hm = _plot_editorial_court_heatmap(df_delayed)
            st.pyplot(fig_hm, width="stretch")
            plt.close(fig_hm)
            st.markdown(
                f"""
                <div class="ps-mini-grid">
                  <div class="ps-mini-tile">
                    <div class="ps-mini-label">Separation Created</div>
                    <div class="ps-mini-val">+{sep_25 * 100:.1f} cm</div>
                    <div class="ps-mini-note">Official SC GT: <strong>+{sep_gt * 100:.1f} cm</strong></div>
                  </div>
                  <div class="ps-mini-tile">
                    <div class="ps-mini-label">Screen Mechanics</div>
                    <div class="ps-mini-val">{n_scr_tot:,}</div>
                    <div class="ps-mini-note">On-ball {on_pct:.1f}% · Off-ball {off_pct:.1f}%</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Section 3: Half-Court Comparative Inference
    st.markdown("### 3. Half-Court Comparative Inference")
    n_scr_sample = causal_report.get("n_screened_shots", "—") if causal_report else "—"
    n_ctrl_sample = causal_report.get("n_control_shots", "—") if causal_report else "—"
    st.caption(
        f"Sample: **{n_scr_sample} screened shots** vs. **{n_ctrl_sample} control shots** (excluding transition). "
        "Observational comparative inference (no causal claims), comparing our 25 fps detector against SkillCorner "
        "official Dynamic Events using Doubly Robust ATT, OLS with match FE, and k-NN matching."
    )

    if hc_det and hc_gt:
        def _fmt_row(source_lbl: str, metric_lbl: str, res: dict, fmt: str = "{:+.4f}", unit: str = "") -> dict:
            ci = res.get("dr_cluster_ci95", [0.0, 0.0])
            return {
                "Screen Source": source_lbl,
                "Outcome / Mechanism": metric_lbl,
                "Screened (raw)": f"{res['raw_treated']:.3f}{unit}",
                "Control (raw)": f"{res['raw_control']:.3f}{unit}",
                "Raw Diff": fmt.format(res["raw_diff"]),
                "OLS + Match FE": fmt.format(res["ols_fe_att"]),
                "DR-ATT": fmt.format(res["dr_att"]),
                "Cluster 95% CI": f"[{ci[0]:+.3f}, {ci[1]:+.3f}]",
            }

        comp_rows = [
            _fmt_row("25 fps Detector", "Spatial xP (pts/shot)", hc_det["xp"]),
            _fmt_row("25 fps Detector", "SkillCorner SQ × V", hc_det["sc_xp"]),
            _fmt_row("25 fps Detector", "Actual PPS (FIBA FGA)", hc_det["actual_pps_fga"]),
            _fmt_row("25 fps Detector", "Closest Def. Dist. (m)", hc_det["mechanisms"]["closest_def_dist_m"]),
            _fmt_row("25 fps Detector", "3PA Share", hc_det["mechanisms"]["is_three"]),
            _fmt_row("25 fps Detector", "Restricted Area Share", hc_det["mechanisms"]["in_ra"]),
            _fmt_row("Official SC GT", "Spatial xP (pts/shot)", hc_gt["xp"]),
            _fmt_row("Official SC GT", "SkillCorner SQ × V", hc_gt["sc_xp"]),
            _fmt_row("Official SC GT", "Actual PPS (FIBA FGA)", hc_gt["actual_pps_fga"]),
            _fmt_row("Official SC GT", "Closest Def. Dist. (m)", hc_gt["closest_def_dist_m"]),
        ]
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Group Balance Gap (Max SMD)", f"{diag.get('max_smd_before', 0):.3f} → {diag.get('max_smd_after', 0):.3f}", "Target < 0.10")
        d2.metric("Effective Control Sample", f"{diag.get('effective_control_n', 0):.0f} / {diag.get('total_controls', 0)}", f"Max weight: {diag.get('max_ctrl_weight', 0):.1f}×")
        d3.metric("Random-Shuffle Placebo Test", f"{placebo.get('placebo_dr_mean', 0):+.4f}", f"95% noise bound: ±{placebo.get('placebo_p95_abs', 0):.4f}")
        d4.metric("Detector vs. Official Event Match", f"{det_gt_ag.get('accuracy', 0)*100:.1f}%", f"Missed: {det_gt_ag.get('gt_only_fn', 0)} | Extra: {det_gt_ag.get('det_only_fp', 0)}")

        with st.expander("Detector transparency (relaxed ±2.0 s vs. strict ±1.0 s) & per-game ΔxP range", expanded=False):
            st.write(
                f"Across the 10 tracked games, mean screened `ΔxP` spans "
                f"**`{diag.get('per_game_delta_xp_min', 0):+.4f}` to `{diag.get('per_game_delta_xp_max', 0):+.4f}`** pts/shot, "
                "highlighting why match-clustered bootstrap intervals are essential."
            )
            if detector_eval:
                ev_rows = []
                for fam in ("on_ball", "off_ball"):
                    f_ev = detector_eval.get(fam, {})
                    s_ev = f_ev.get("strict_1s", {})
                    ev_rows.append({
                        "Family": fam,
                        "GT Events": f_ev.get("gt_count"),
                        "Detected": f_ev.get("det_count"),
                        "Relaxed ±2 s F1": f_ev.get("f1"),
                        "Strict ±1 s (exact pair) Prec": s_ev.get("precision"),
                        "Strict ±1 s (exact pair) Rec": s_ev.get("recall"),
                        "Strict ±1 s F1": s_ev.get("f1"),
                    })
                st.dataframe(pd.DataFrame(ev_rows), width="stretch", hide_index=True)

    # Section 4: Direct vs. Delayed Advantage
    st.markdown("### 4. Post-Screen Timing: Direct (0 Passes) vs. Delayed Advantage (1–2 Passes)")

    summary_del = compute_delay_profile_summary(df_delayed, CORE_DELAY_CATS, half_court_only=True)

    c_l, c_r = st.columns([1.2, 1.0])
    with c_l:
        fig_del = go.Figure()
        fig_del.add_trace(go.Bar(name="Spatial xP", x=summary_del["Category"], y=summary_del["Spatial xP"], marker_color=ORANGE))
        fig_del.add_trace(go.Bar(name="SkillCorner SQ×V", x=summary_del["Category"], y=summary_del["SkillCorner SQ×V"], marker_color=SLATE))
        fig_del.add_trace(go.Bar(name="Actual PPS (FIBA FGA)", x=summary_del["Category"], y=summary_del["Actual PPS (FIBA FGA)"], marker_color=TEAL))
        apply_editorial_plotly_layout(
            fig_del,
            title="Half-Court Quality vs. Actual Conversion by Pass Depth",
            height=380,
            yaxis_title="Points / shot",
            barmode="group",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            margin=dict(l=20, r=20, t=58, b=52),
        )
        st.plotly_chart(fig_del, width="stretch")

    with c_r:
        row_1p = summary_del[summary_del["Category"] == CAT_DELAYED_1]
        if not row_1p.empty:
            r1 = row_1p.iloc[0]
            render_takeaway_banner(
                lead=f"1-Pass Kickout Variance (N={int(r1['N'])}):",
                body=(
                    f"1-pass shots generate {r1['Corner 3 Share (%)']:.1f}% Corner 3s and strong expected quality "
                    f"(Spatial xP = {r1['Spatial xP']:.3f}, SC SQ×V = {r1['SkillCorner SQ×V']:.3f}), yet actual PPS fell to "
                    f"{r1['Actual PPS (FIBA FGA)']:.3f} because Corner 3s went {r1['Corner 3 FG']} "
                    f"({r1['Corner 3 FG%']:.1f}%, 95% Wilson CI {r1['Corner 3 CI95']})."
                ),
            )
        fig_dxp = go.Figure()
        err_hi = summary_del["ΔxP CI95 Hi"] - summary_del["ΔxP (vs matched ctrl)"]
        err_lo = summary_del["ΔxP (vs matched ctrl)"] - summary_del["ΔxP CI95 Lo"]
        fig_dxp.add_trace(go.Bar(
            x=summary_del["Category"],
            y=summary_del["ΔxP (vs matched ctrl)"],
            error_y=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo, color=SLATE),
            marker_color=["#94A3B8", SLATE, AMBER, ORANGE],
        ))
        fig_dxp.add_hline(y=0.0, line_dash="dash", line_color=COURT_LINE)
        apply_editorial_plotly_layout(
            fig_dxp,
            title="ΔxP vs. Matched Controls",
            height=245,
            yaxis_title="ΔxP (pts/shot)",
            margin=dict(l=20, r=20, t=46, b=42),
        )
        st.plotly_chart(fig_dxp, width="stretch")

    st.dataframe(
        summary_del[[
            "Category", "N", "N_FGA", "Spatial xP", "SkillCorner SQ×V", "Actual PPS (FIBA FGA)",
            "ΔxP (vs matched ctrl)", "Corner 3 Share (%)", "Corner 3 FG", "Corner 3 CI95",
        ]].style.format({
            "Spatial xP": "{:.3f}",
            "SkillCorner SQ×V": "{:.3f}",
            "Actual PPS (FIBA FGA)": "{:.3f}",
            "ΔxP (vs matched ctrl)": "{:+.4f}",
            "Corner 3 Share (%)": "{:.1f}%",
        }, na_rep="—"),
        width="stretch",
        hide_index=True,
    )

    hc_del = df_delayed[df_delayed["in_half_court"].astype(bool)] if "in_half_court" in df_delayed.columns else df_delayed
    fig_c = _plot_fiba_direct_vs_delayed_courts(
        hc_del[hc_del["delay_category"] == CAT_DIRECT],
        hc_del[hc_del["delay_category"].isin([CAT_DELAYED_1, CAT_DELAYED_2])],
    )
    st.pyplot(fig_c, width="stretch")
    plt.close(fig_c)

    # Section 5: Subgroups (strict N >= 30 discipline)
    st.markdown("### 5. Half-Court Subgroups (Strict `N ≥ 30` Discipline)")
    show_low_n = st.checkbox("Show small subgroups (N < 30, high uncertainty)", value=False, key="tab1_show_low_n")

    sub_tabs = st.tabs(["By Screen Subtype", "By Coverage (Family × Def.)", "By Shooter Role"])
    for t_obj, report_key in zip(sub_tabs, ["by_subtype", "by_coverage", "by_role"]):
        with t_obj:
            raw_dict = causal_report.get(report_key, {})
            if not raw_dict:
                st.info("No subgroup data available.")
                continue
            rows = []
            for label, vals in raw_dict.items():
                ci = vals.get("delta_xp_ci95", [0.0, 0.0])
                rows.append({
                    "Group": label,
                    "N": int(vals["n_shots"]),
                    "Reliable": "✓ N≥30" if vals.get("reliable_n30") else "Low N",
                    "Spatial xP": vals.get("mean_xp"),
                    "SC SQ×V": vals.get("mean_sc_xp"),
                    "Actual PPS (FGA)": vals.get("actual_pps_fga"),
                    "ΔxP (matched)": vals.get("mean_delta_xp"),
                    "Cluster 95% CI": f"[{ci[0]:+.3f}, {ci[1]:+.3f}]",
                    "Sep. vs Ctrl (m)": vals.get("mean_sep_vs_ctrl_m"),
                })
            df_sub = pd.DataFrame(rows).sort_values("N", ascending=False)
            if not show_low_n:
                df_sub = df_sub[df_sub["N"] >= 30]
            if df_sub.empty:
                st.info("No subgroups reach N ≥ 30.")
            else:
                st.dataframe(
                    df_sub.style.format({
                        "Spatial xP": "{:.3f}",
                        "SC SQ×V": "{:.3f}",
                        "Actual PPS (FGA)": "{:.3f}",
                        "ΔxP (matched)": "{:+.4f}",
                        "Sep. vs Ctrl (m)": "{:+.3f}",
                    }, na_rep="—"),
                    width="stretch",
                    hide_index=True,
                )
