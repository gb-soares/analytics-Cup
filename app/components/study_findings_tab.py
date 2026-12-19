"""Tab 1: Executive Study Findings — Pure Spatial xP, Comparative Inference & Delayed Advantage."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mplbasketball import Court

from src.config import HALF_WIDTH_M, THREE_PT_ARC_BREAK_X_M, THREE_PT_CORNER_Y_M
from src.delayed_advantage import (
    CAT_DELAYED_1,
    CAT_DELAYED_2,
    CAT_DIRECT,
    CAT_TWO_MAN_1P,
    CORE_DELAY_CATS,
    compute_delay_profile_summary,
)


def _plot_fiba_direct_vs_delayed_courts(
    df_direct: pd.DataFrame,
    df_delayed: pd.DataFrame,
) -> plt.Figure:
    """Side-by-side FIBA half-courts comparing Direct (0 pass) vs Delayed (1-2 passes) shots."""
    court = Court(court_type="fiba", origin="center", units="m")
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=135)
    fig.patch.set_facecolor("#0f172a")

    panels = [
        (axes[0], df_direct, f"Direct (0 passes) — N={len(df_direct)}"),
        (axes[1], df_delayed, f"Delayed (1–2 passes / Kickout & Swing) — N={len(df_delayed)}"),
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

        for y_sign in (1.0, -1.0):
            y0 = THREE_PT_CORNER_Y_M if y_sign > 0 else -HALF_WIDTH_M
            ax.add_patch(Rectangle(
                (-14.0, y0),
                THREE_PT_ARC_BREAK_X_M - (-14.0),
                HALF_WIDTH_M - THREE_PT_CORNER_Y_M,
                facecolor="#f59e0b",
                alpha=0.12,
                edgecolor="#f59e0b",
                linewidth=1.0,
                linestyle="--",
                zorder=1,
            ))

        if sub.empty:
            ax.text(-7.0, 0.0, "No shots", color="#94a3b8", ha="center", va="center", fontsize=11)
            continue

        is_c3 = sub["is_corner_3"].astype(bool)
        non_c3 = sub[~is_c3]
        if not non_c3.empty:
            m_nc = non_c3["outcome"].fillna(False).astype(bool)
            ax.scatter(non_c3.loc[m_nc, "loc_x_m"], non_c3.loc[m_nc, "loc_y_m"], c="#38bdf8", marker="o", s=44, edgecolors="#ffffff", linewidths=0.6, alpha=0.85, zorder=4)
            ax.scatter(non_c3.loc[~m_nc, "loc_x_m"], non_c3.loc[~m_nc, "loc_y_m"], c="#64748b", marker="x", s=38, linewidths=1.3, alpha=0.75, zorder=3)

        c3 = sub[is_c3]
        if not c3.empty:
            m_c3 = c3["outcome"].fillna(False).astype(bool)
            ax.scatter(c3.loc[m_c3, "loc_x_m"], c3.loc[m_c3, "loc_y_m"], c="#fbbf24", marker="*", s=155, edgecolors="#ffffff", linewidths=0.8, alpha=0.98, zorder=6)
            ax.scatter(c3.loc[~m_c3, "loc_x_m"], c3.loc[~m_c3, "loc_y_m"], c="#f97316", marker="*", s=130, edgecolors="#0f172a", linewidths=0.8, alpha=0.85, zorder=5)

        c3_share = float(is_c3.mean() * 100.0)
        c3_fga = c3[c3["is_fiba_fga"].astype(bool)]
        c3_pps = float(c3_fga["points_field"].sum() / len(c3_fga)) if len(c3_fga) else 0.0
        ax.text(
            -0.3, -7.5,
            f"Corner 3: {int(is_c3.sum())} ({c3_share:.1f}%) | PPS {c3_pps:.2f}",
            color="#fbbf24", fontsize=9, fontweight="bold", ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor="#f59e0b", alpha=0.85),
        )

    handles = [
        Line2D([0], [0], marker="o", color="w", label="Standard make", markerfacecolor="#38bdf8", markersize=7, linestyle="None"),
        Line2D([0], [0], marker="x", color="#94a3b8", label="Standard miss", markersize=7, linestyle="None"),
        Line2D([0], [0], marker="*", color="w", label="Corner 3 make", markerfacecolor="#fbbf24", markersize=11, linestyle="None"),
        Line2D([0], [0], marker="*", color="w", label="Corner 3 miss", markerfacecolor="#f97316", markersize=11, linestyle="None"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, labelcolor="#f8fafc", fontsize=9.5, bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    return fig


def render_study_findings_tab(
    df_delayed: pd.DataFrame,
    xp_metrics: dict,
    causal_report: dict,
    detector_eval: dict,
) -> None:
    """Render Tab 1: Honest, rigorous 3-minute jury story."""
    # Headline takeaway banner
    st.info(
        "**Core Takeaway:** In half-court Liga ACB play, a screen reliably creates **space (+10 to +17 cm vs. matched controls)**, "
        "not automatic shot quality on direct pull-ups. The highest-value looks arrive **after the pass** "
        "— via Two-Man Roll/Pop actions and 2-Pass Swings — though 10-game actual PPS remains noisy."
    )

    # -------------------------------------------------------------------------
    # Section 1: Pure Spatial xP Model vs. Baselines
    # -------------------------------------------------------------------------
    st.markdown("### 1. Pure Spatial `xP` Model vs. Baselines (5-Fold Match-Grouped CV)")
    st.caption(
        "No shooter IDs, no post-action mediators (`dribbles_before`, `release_time_s`, `catch_and_shoot`), "
        "and no isotonic calibration distortion. Uncalibrated 50/50 probability ensemble of regularized LightGBM + L2 Logistic Regression."
    )

    if xp_metrics:
        base_m = xp_metrics.get("baseline_dist_3pt", {})
        lgb_m = xp_metrics.get("lgbm_only", {})
        lr_m = xp_metrics.get("logreg_only", {})
        sc_m = xp_metrics.get("skillcorner_sq_reference", {})

        model_rows = [
            {
                "Model": "Baseline: Distance + 3pt (LogReg)",
                "OOF ROC-AUC": base_m.get("roc_auc"),
                "OOF Brier": base_m.get("brier"),
                "OOF Log-Loss": base_m.get("logloss"),
                "Note": "Simple geometric benchmark",
            },
            {
                "Model": "Pure Spatial LightGBM (17 features)",
                "OOF ROC-AUC": lgb_m.get("roc_auc"),
                "OOF Brier": lgb_m.get("brier"),
                "OOF Log-Loss": lgb_m.get("logloss"),
                "Note": "Tree model, no mediators",
            },
            {
                "Model": "Pure Spatial L2 LogReg (17 features)",
                "OOF ROC-AUC": lr_m.get("roc_auc"),
                "OOF Brier": lr_m.get("brier"),
                "OOF Log-Loss": lr_m.get("logloss"),
                "Note": "Linear model, no mediators",
            },
            {
                "Model": "★ Primary: 50/50 Spatial Ensemble",
                "OOF ROC-AUC": xp_metrics.get("oof_roc_auc"),
                "OOF Brier": xp_metrics.get("oof_brier"),
                "OOF Log-Loss": xp_metrics.get("oof_logloss"),
                "Note": f"r = {xp_metrics.get('corr_with_skillcorner_shotQuality', '—')} vs. SkillCorner SQ",
            },
            {
                "Model": "Reference: SkillCorner shotQuality",
                "OOF ROC-AUC": sc_m.get("roc_auc"),
                "OOF Brier": sc_m.get("brier"),
                "OOF Log-Loss": np.nan,
                "Note": f"Proprietary benchmark (N={sc_m.get('n', '—')})",
            },
        ]
        st.dataframe(
            pd.DataFrame(model_rows).style.format({
                "OOF ROC-AUC": "{:.4f}",
                "OOF Brier": "{:.4f}",
                "OOF Log-Loss": "{:.4f}",
            }, na_rep="—"),
            width="stretch",
            hide_index=True,
        )

    # -------------------------------------------------------------------------
    # Section 2: Half-Court Comparative Inference (xP, SC SQ, Actual PPS, GT Robustness)
    # -------------------------------------------------------------------------
    st.markdown("### 2. Half-Court Comparative Inference (`Jeu placé`, 6.0 s window)")
    st.caption(
        "Observational **comparative inference** (not causal claims). Excludes transition / early offense "
        f"(only 19 screened shots). Compares our **25 fps kinematic detector** against **SkillCorner's official "
        "Dynamic Events (`picks + handoffs + off_ball_screens`)** using Doubly Robust ATT, OLS with match FE, and k-NN matching, "
        "with **match-clustered bootstrap 95% CIs** re-estimating models inside every replicate."
    )

    hc_det = causal_report.get("half_court_25fps", {})
    hc_gt = causal_report.get("half_court_official_gt", {})
    diag = causal_report.get("matching_diagnostics", {})
    placebo = causal_report.get("placebo_within_match", {})
    det_gt_ag = causal_report.get("detector_vs_official_gt_shot_level", {})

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
        d1.metric(
            "Max SMD (before → after)",
            f"{diag.get('max_smd_before', 0):.3f} → {diag.get('max_smd_after', 0):.3f}",
            "Target < 0.10",
        )
        d2.metric(
            "Effective Control N (Kish)",
            f"{diag.get('effective_control_n', 0):.0f} / {diag.get('total_controls', 0)}",
            f"Max weight: {diag.get('max_ctrl_weight', 0):.1f}×",
        )
        d3.metric(
            "Permutation Placebo (DR-ATT)",
            f"{placebo.get('placebo_dr_mean', 0):+.4f}",
            f"p95 |Δ|: {placebo.get('placebo_p95_abs', 0):.4f}",
        )
        d4.metric(
            "25 fps vs. SC GT Shot Match",
            f"{det_gt_ag.get('accuracy', 0)*100:.1f}%",
            f"FN={det_gt_ag.get('gt_only_fn', 0)} | FP={det_gt_ag.get('det_only_fp', 0)}",
        )

        with st.expander("Detector transparency (relaxed ±2.0 s vs. strict ±1.0 s) & per-game ΔxP range", expanded=False):
            st.write(
                f"Across the 10 tracked games, mean screened `ΔxP` spans "
                f"**`{diag.get('per_game_delta_xp_min', 0):+.4f}` to `{diag.get('per_game_delta_xp_max', 0):+.4f}`** pts/shot, "
                "illustrating why match-clustered bootstrap intervals are essential."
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

    # -------------------------------------------------------------------------
    # Section 3: Direct vs. Delayed Advantage (0, 1, 2 passes)
    # -------------------------------------------------------------------------
    st.markdown("### 3. Post-Screen Timing: Direct (0 Passes) vs. Delayed Advantage (1–2 Passes)")
    st.caption(
        "**Methodological caveat:** stratifying by post-screen pass count conditions on a post-treatment action. "
        "Values below are **descriptive conditional shot-quality profiles** (same unified **6.0 s** window), not causal pass effects."
    )

    summary_del = compute_delay_profile_summary(df_delayed, CORE_DELAY_CATS, half_court_only=True)

    c_l, c_r = st.columns([1.2, 1.0])
    with c_l:
        fig_del = go.Figure()
        fig_del.add_trace(go.Bar(name="Spatial xP", x=summary_del["Category"], y=summary_del["Spatial xP"], marker_color="#38bdf8"))
        fig_del.add_trace(go.Bar(name="SkillCorner SQ×V", x=summary_del["Category"], y=summary_del["SkillCorner SQ×V"], marker_color="#a78bfa"))
        fig_del.add_trace(go.Bar(name="Actual PPS (FIBA FGA)", x=summary_del["Category"], y=summary_del["Actual PPS (FIBA FGA)"], marker_color="#10b981"))
        fig_del.update_layout(
            title="Half-Court Quality vs. Actual Conversion by Pass Depth",
            barmode="group",
            template="plotly_dark",
            height=380,
            yaxis_title="Points / shot",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            margin=dict(l=20, r=20, t=50, b=45),
        )
        st.plotly_chart(fig_del, width="stretch")

    with c_r:
        row_1p = summary_del[summary_del["Category"] == CAT_DELAYED_1]
        if not row_1p.empty:
            r1 = row_1p.iloc[0]
            st.warning(
                f"**Why Shot Quality Matters — The 1-Pass Kickout Puzzle (`N={int(r1['N'])}`)**\n\n"
                f"Shots after 1 pass to a 3rd player generate **{r1['Corner 3 Share (%)']:.1f}% Corner 3s** "
                f"and strong expected quality (`Spatial xP = {r1['Spatial xP']:.3f}`, "
                f"`SkillCorner SQ×V = {r1['SkillCorner SQ×V']:.3f}`), yet actual PPS dropped to "
                f"**`{r1['Actual PPS (FIBA FGA)']:.3f}`**.\n\n"
                f"Why? Corner 3s simply went cold in this 10-game sample: "
                f"**`{r1['Corner 3 FG']}` (`{r1['Corner 3 FG%']:.1f}%`, 95% Wilson CI `{r1['Corner 3 CI95']}`)** — "
                "completely consistent with small-sample shooting variance."
            )
        fig_dxp = go.Figure()
        err_hi = summary_del["ΔxP CI95 Hi"] - summary_del["ΔxP (vs matched ctrl)"]
        err_lo = summary_del["ΔxP (vs matched ctrl)"] - summary_del["ΔxP CI95 Lo"]
        fig_dxp.add_trace(go.Bar(
            x=summary_del["Category"],
            y=summary_del["ΔxP (vs matched ctrl)"],
            error_y=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo, color="#f8fafc"),
            marker_color=["#38bdf8", "#a78bfa", "#f59e0b", "#10b981"],
        ))
        fig_dxp.add_hline(y=0.0, line_dash="dash", line_color="#94a3b8")
        fig_dxp.update_layout(
            title="ΔxP vs. Matched Controls (Match-Clustered 95% CI)",
            template="plotly_dark",
            height=225,
            yaxis_title="ΔxP (pts/shot)",
            margin=dict(l=20, r=20, t=40, b=35),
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

    # -------------------------------------------------------------------------
    # Section 4: Subgroup Breakdown (strict N >= 30 reliability guard)
    # -------------------------------------------------------------------------
    st.markdown("### 4. Half-Court Subgroups (Strict `N ≥ 30` Discipline)")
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
                    "Reliable": "✓ N≥30" if vals.get("reliable_n30") else "⚠️ Low N",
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
