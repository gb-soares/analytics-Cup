"""Tab 2: What-If Tactical Spacing Simulator, 25 fps Film Room & FIBA Shot Explorer."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.lines import Line2D
from mplbasketball import Court

from app.components.shot_screen_explorer import render_shot_screen_explorer
from app.components.tracking_player_2d import render_tracking_player_2d
from app.theme import (
    AMBER,
    BG_CARD,
    BORDER,
    INK,
    INK_SECONDARY,
    ORANGE,
    RED,
    SLATE,
    draw_editorial_fiba_court,
    render_kpi_card,
    render_takeaway_banner,
)
from src.tactical_decision import (
    DEFENSE_TYPES,
    DEF_ROLES,
    DEFAULT_SIM_PARAMS,
    OFF_ROLES,
    PRESETS,
    SCREEN_TYPES,
    evaluate_tactical_choices,
    load_possession_snapshot,
)


def _plot_tactical_decision_court(
    off_players: dict[str, tuple[float, float]],
    def_players: dict[str, tuple[float, float]],
    xp_by_role: dict[str, float],
    summary: dict,
    screen_type: str,
    defense_type: str,
) -> plt.Figure:
    """Plot light editorial FIBA half-court with 5 attackers, 5 defenders, xP, and What-If path."""
    best_role = summary["best_role"]
    action_type = summary["best_action_type"]
    relay_role = summary.get("best_relay")
    end_xy = summary.get("best_end_xy", off_players[best_role])

    court = Court(court_type="fiba", origin="center", units="m")
    fig, ax = plt.subplots(figsize=(8.8, 6.0), dpi=130)
    fig.patch.set_facecolor(BG_CARD)
    ax.set_facecolor(BG_CARD)
    draw_editorial_fiba_court(ax, court)
    ax.set_xlim(-14.6, 0.8)
    ax.set_ylim(-8.1, 8.1)
    ax.set_title(
        f"What-If: {screen_type} vs. {defense_type} — Top-ranked: {summary['best_option']}",
        color=INK, fontsize=10.5, fontweight="bold", pad=8, family="serif",
    )

    px, py = off_players["Ball Handler"]
    sx, sy = off_players["Screener"]
    ax.plot([px, sx], [py, sy], color=AMBER, linestyle="--", linewidth=1.8, alpha=0.85, zorder=3)

    if action_type == "2p" and relay_role:
        rx, ry = off_players[relay_role]
        tx, ty = off_players[best_role]
        ax.annotate("", xy=(rx, ry), xytext=(px, py), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2.4, shrinkA=10, shrinkB=10), zorder=4)
        ax.annotate("", xy=(tx, ty), xytext=(rx, ry), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2.4, shrinkA=10, shrinkB=10), zorder=4)
    elif action_type == "drive":
        tx, ty = off_players[best_role]
        ex, ey = end_xy
        ax.annotate("", xy=(tx, ty), xytext=(px, py), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2.4, shrinkA=10, shrinkB=10), zorder=4)
        ax.annotate("", xy=(ex, ey), xytext=(tx, ty), arrowprops=dict(arrowstyle="->", color=SLATE, lw=2.2, ls="--", shrinkA=8, shrinkB=6), zorder=4)
    elif action_type == "roll":
        ex, ey = end_xy
        ax.annotate("", xy=(ex, ey), xytext=(px, py), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2.4, shrinkA=10, shrinkB=6), zorder=4)
        ax.annotate("", xy=(ex, ey), xytext=(sx, sy), arrowprops=dict(arrowstyle="->", color=SLATE, lw=2.0, ls="--", shrinkA=8, shrinkB=6), zorder=4)
    elif best_role != "Ball Handler":
        tx, ty = off_players[best_role]
        ax.annotate("", xy=(tx, ty), xytext=(px, py), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2.6, shrinkA=10, shrinkB=10), zorder=4)

    for role in OFF_ROLES:
        ox, oy = off_players[role]
        is_best = role == best_role
        xp_val = xp_by_role.get(role, 0.0)
        ax.scatter(
            [ox], [oy],
            s=205 if is_best else 140,
            c=ORANGE if is_best else SLATE,
            edgecolors="#FFFFFF",
            linewidths=1.8 if is_best else 1.0,
            zorder=5,
        )
        ax.text(
            ox, oy + 0.44,
            f"{role}\nxP={xp_val:.2f}",
            color=INK,
            fontsize=8.0,
            fontweight="bold" if is_best else "normal",
            ha="center", va="bottom", zorder=6,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.72),
        )

    for role in DEF_ROLES:
        dx, dy = def_players[role]
        ax.scatter([dx], [dy], s=110, c=RED, marker="X", edgecolors="#FFFFFF", linewidths=0.7, zorder=5)

    handles = [
        Line2D([0], [0], marker="o", color="w", label="Offense", markerfacecolor=SLATE, markersize=8, linestyle="None"),
        Line2D([0], [0], marker="o", color="w", label="Top What-If option", markerfacecolor=ORANGE, markersize=9, linestyle="None"),
        Line2D([0], [0], marker="X", color="w", label="Defense", markerfacecolor=RED, markersize=8, linestyle="None"),
    ]
    ax.legend(handles=handles, loc="upper right", facecolor=BG_CARD, edgecolor=BORDER, labelcolor=INK_SECONDARY, fontsize=8.5)
    fig.tight_layout()
    return fig


def _render_what_if_simulator(df_delayed: pd.DataFrame, sim_validation: dict | None = None) -> None:
    """Interactive post-screen What-If spacing simulator with backtest validation."""
    st.subheader("What-If Tactical Spacing Simulator (Heuristic + Spatial xP Model)")
    st.caption(
        "Interactive coaching sandbox combining the trained 17-feature spatial `xP` ensemble, geometric passing-lane "
        "clearance, transparent defender-rotation heuristics, and Empirical Bayes shrunk `(screen × coverage)` priors."
    )

    # Display empirical backtest validation summary with editorial KPI cards
    if sim_validation and sim_validation.get("n_evaluated", 0) >= 10:
        n_ev = int(sim_validation["n_evaluated"])
        corr_v = float(sim_validation.get("corr_sim_vs_actual_xp", 0.0))
        pr_pass = float(sim_validation.get("actual_pass_rate_when_sim_says_pass") or 0.0) * 100.0
        pr_shoot = float(sim_validation.get("actual_pass_rate_when_sim_says_shoot") or 0.0) * 100.0
        auc_v = sim_validation.get("pass_prediction_roc_auc")
        align_v = float(sim_validation.get("decision_alignment_rate") or 0.0) * 100.0
        v1, v2, v3, v4 = st.columns(4)
        with v1:
            render_kpi_card("Tested Real Possessions", f"{n_ev}", "Half-court at screen moment", 100.0, "Real 25 fps test sample")
        with v2:
            render_kpi_card("Predicted vs. Actual xP (r)", f"{corr_v:+.3f}", "Static screen-moment snapshot", max(5.0, abs(corr_v) * 100.0), "Sandbox tool, not a future predictor")
        with v3:
            render_kpi_card("Pass Rate When Sim Says Pass", f"{pr_pass:.1f}%", f"vs. {pr_shoot:.1f}% when sim says shoot", pr_pass, "Matches real pass vs. shoot choices")
        with v4:
            auc_f = float(auc_v) if auc_v is not None else 0.5
            render_kpi_card(
                "Pass vs. Shoot Accuracy (AUC)",
                f"{auc_f:.3f}" if auc_v is not None else "—",
                f"Decision match: {align_v:.1f}%",
                max(5.0, min(100.0, (auc_f - 0.5) / 0.25 * 100.0)),
                "Directional check on real plays",
            )

    # Row 1: starting geometry source selector (preset or real possession) BEFORE screen/defense widgets
    c_src, c_pick = st.columns([1.2, 2.0])
    with c_src:
        src_mode = st.radio(
            "Starting geometry",
            options=["Tactical preset", "Real 25 fps possession"],
            horizontal=True,
            key="td_src_mode",
        )

    loaded_screen_type: str | None = None
    loaded_defense_type: str | None = None
    loaded_shot_clock: int | None = None

    with c_pick:
        if src_mode == "Tactical preset":
            preset_name = st.selectbox("Preset", list(PRESETS.keys()), key="td_preset_name")
            base_sig = f"preset:{preset_name}"
            base_coords = PRESETS[preset_name]
        else:
            screened_poss = df_delayed[
                df_delayed["has_screen"].astype(bool) & df_delayed["screen_frame"].notna()
            ].copy()
            if "in_half_court" in screened_poss.columns:
                screened_poss = screened_poss[screened_poss["in_half_court"].astype(bool)]
            if screened_poss.empty:
                st.warning("No 25 fps half-court screened possessions available.")
                base_sig = "preset:5-Out High PnR"
                base_coords = PRESETS["5-Out High PnR"]
            else:
                screened_poss["label"] = (
                    "Game " + screened_poss["gameId"].astype(str)
                    + " | " + screened_poss["screen_subtype"].astype(str)
                    + " vs. " + screened_poss["screen_coverage"].astype(str)
                    + " | ΔxP=" + screened_poss["delta_xp"].map(lambda v: f"{v:+.3f}" if pd.notna(v) else "—")
                )
                sel_label = st.selectbox(
                    "Load real possession (screen frame)",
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
                base_coords = snap if snap is not None else PRESETS["5-Out High PnR"]
                st_val = str(row.get("screen_subtype", ""))
                if st_val in SCREEN_TYPES:
                    loaded_screen_type = st_val
                df_val = str(row.get("screen_coverage", ""))
                if df_val in DEFENSE_TYPES:
                    loaded_defense_type = df_val
                sc_raw = row.get("shot_clock", np.nan)
                if pd.notna(sc_raw) and np.isfinite(float(sc_raw)):
                    loaded_shot_clock = int(np.clip(round(float(sc_raw)), 2, 24))

    # Sync coordinates AND screen/defense/clock BEFORE instantiating those widgets
    if st.session_state.get("td_loaded_sig") != base_sig:
        for role, (x_v, y_v) in base_coords["off"].items():
            st.session_state[f"td_off_x_{role}"] = float(x_v)
            st.session_state[f"td_off_y_{role}"] = float(y_v)
        for role, (x_v, y_v) in base_coords["def"].items():
            st.session_state[f"td_def_x_{role}"] = float(x_v)
            st.session_state[f"td_def_y_{role}"] = float(y_v)
        if src_mode == "Real 25 fps possession":
            if loaded_screen_type is not None:
                st.session_state["td_screen_type"] = loaded_screen_type
            if loaded_defense_type is not None:
                st.session_state["td_defense_type"] = loaded_defense_type
            if loaded_shot_clock is not None:
                st.session_state["td_shot_clock"] = loaded_shot_clock
        st.session_state["td_loaded_sig"] = base_sig

    # Row 2: screen type, defensive coverage, and shot clock (still editable afterward)
    c_scr, c_def, c_clk = st.columns([1.1, 1.1, 1.0])
    with c_scr:
        sel_screen = st.selectbox("Screen type", SCREEN_TYPES, key="td_screen_type")
    with c_def:
        sel_defense = st.selectbox("Defensive coverage", DEFENSE_TYPES, key="td_defense_type")
    with c_clk:
        shot_clock = st.slider("Shot clock (s)", min_value=2, max_value=24, value=12, key="td_shot_clock")

    with st.expander("Transparent What-If physics assumptions (adjustable)", expanded=False):
        p1, p2, p3, p4 = st.columns(4)
        close_spd = p1.slider("Closeout speed (m/s, d<2.2m)", 0.0, 3.0, DEFAULT_SIM_PARAMS["closeout_speed_mps"], 0.1, key="td_p_close")
        help_shift = p2.slider("Help rotation shift (m)", 0.0, 2.5, DEFAULT_SIM_PARAMS["drive_help_shift_m"], 0.1, key="td_p_help")
        two_p_rot = p3.slider("2-pass closeout shift (m)", 0.0, 2.5, DEFAULT_SIM_PARAMS["two_pass_closeout_m"], 0.1, key="td_p_2p")
        prior_w = p4.slider("EB historical prior weight", 0.0, 1.0, DEFAULT_SIM_PARAMS["empirical_prior_weight"], 0.05, key="td_p_w")
        sim_params = {
            **DEFAULT_SIM_PARAMS,
            "closeout_speed_mps": float(close_spd),
            "drive_help_shift_m": float(help_shift),
            "two_pass_closeout_m": float(two_p_rot),
            "empirical_prior_weight": float(prior_w),
        }

    with st.expander("Adjust 10 player positions freely (FIBA meters)", expanded=False):
        col_o, col_d = st.columns(2)
        with col_o:
            st.markdown("**Offense (`x ∈ [-13.8, -0.2]`, `y ∈ [-7.3, 7.3]`)**")
            for role in OFF_ROLES:
                c1, c2 = st.columns(2)
                c1.slider(f"{role} X", -13.8, -0.2, step=0.2, key=f"td_off_x_{role}")
                c2.slider(f"{role} Y", -7.3, 7.3, step=0.2, key=f"td_off_y_{role}")
        with col_d:
            st.markdown("**Defense (`x ∈ [-13.8, -0.2]`, `y ∈ [-7.3, 7.3]`)**")
            for role in DEF_ROLES:
                c1, c2 = st.columns(2)
                c1.slider(f"{role} X", -13.8, -0.2, step=0.2, key=f"td_def_x_{role}")
                c2.slider(f"{role} Y", -7.3, 7.3, step=0.2, key=f"td_def_y_{role}")

    off_players = {role: (float(st.session_state[f"td_off_x_{role}"]), float(st.session_state[f"td_off_y_{role}"])) for role in OFF_ROLES}
    def_players = {role: (float(st.session_state[f"td_def_x_{role}"]), float(st.session_state[f"td_def_y_{role}"])) for role in DEF_ROLES}

    df_ranked, summary = evaluate_tactical_choices(
        off_players=off_players,
        def_players=def_players,
        screen_type=sel_screen,
        defense_type=sel_defense,
        shot_clock=float(shot_clock),
        df_delayed=df_delayed,
        sim_params=sim_params,
    )

    render_takeaway_banner(
        lead=f"Top-ranked What-If scenario: {summary['best_option']}",
        body=(
            f"Score {summary['best_score']:.3f} · Spatial xP = {summary['best_xp']:.3f} pts/shot "
            f"(EB-shrunk 2-pass prior for {sel_screen} × {sel_defense}: {summary['delayed_2p_dxp']:+.4f}, N={summary['delayed_2p_n']})."
        ),
    )

    c_map, c_tbl = st.columns([1.15, 1.0])
    with c_map:
        fig_td = _plot_tactical_decision_court(off_players, def_players, summary["xp_by_role"], summary, sel_screen, sel_defense)
        st.pyplot(fig_td, width="stretch")
        plt.close(fig_td)

    with c_tbl:
        st.markdown("**Option Ranking (0, 1 pass C&S / Roll / Drive, 2 passes)**")
        disp_cols = [c for c in df_ranked.columns if c not in ("role", "action_type", "relay_role", "end_xy")]
        st.dataframe(
            df_ranked[disp_cols].style.format({
                "Spatial xP": "{:.3f}",
                "Pass Feasibility": "{:.2f}",
                "Def. Lane (m)": "{:.2f}",
                "EB Prior ΔxP": "{:+.4f}",
                "What-If Score": "{:.3f}",
            }, na_rep="—"),
            width="stretch",
            hide_index=True,
        )


def render_tactical_simulator_tab(
    df_delayed: pd.DataFrame,
    df_screens: pd.DataFrame,
    rosters: pd.DataFrame,
    matches: pd.DataFrame,
    sim_validation: dict | None = None,
) -> None:
    """Render Tab 2 combining the What-If Simulator, 25 fps Film Room, and Shot Explorer."""
    _render_what_if_simulator(df_delayed=df_delayed, sim_validation=sim_validation)

    st.markdown("---")
    view_mode = st.radio(
        "Inspect real 25 fps data",
        options=["🎬 25 fps Sequence Film Room", "🎯 FIBA Half-Court Shot & Screen Explorer"],
        horizontal=True,
        key="tab2_subview",
    )
    if view_mode.startswith("🎬"):
        render_tracking_player_2d(df_shots=df_delayed, df_screens=df_screens, rosters=rosters, matches=matches)
    else:
        render_shot_screen_explorer(df_shots=df_delayed, df_screens=df_screens, rosters=rosters, matches=matches)
