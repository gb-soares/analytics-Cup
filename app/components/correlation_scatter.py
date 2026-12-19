"""Configurable 2D Correlation Analyzer (Players & Teams — Season & 25 fps Micro)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from app.theme import ORANGE, SLATE, apply_editorial_plotly_layout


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

    sh_scr = df_shots[df_shots["has_screen"] & df_shots["delta_xp"].notna()].groupby("shooterId", as_index=False).agg(
        micro_screened_shots=("id", "count"),
        micro_delta_xp_mean=("delta_xp", "mean"),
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
    merged["team_name"] = merged["player_id"].map(t_map).fillna("Unknown")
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
    for m in matches.itertuples(index=False):
        t_map[int(m.home_team["id"])] = str(m.home_team["name"])
        t_map[int(m.away_team["id"])] = str(m.away_team["name"])

    sh = df_shots.groupby("offTeamId", as_index=False).agg(
        micro_shots=("id", "count"),
        micro_xp_mean=("xp", "mean"),
        micro_pps=("points_scored", "mean"),
        micro_open_rate=("contestLevel", lambda s: float(s.isin(["open", "light"]).mean())),
        micro_screened_shot_share=("has_screen", "mean"),
    )
    sh["micro_pps_minus_xp"] = sh["micro_pps"] - sh["micro_xp_mean"]

    sh_scr = df_shots[df_shots["has_screen"] & df_shots["delta_xp"].notna()].groupby("offTeamId", as_index=False).agg(
        micro_delta_xp_mean=("delta_xp", "mean"),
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
    """Render configurable 2D descriptive correlation scatter (non-causal)."""
    st.subheader("2D Descriptive Correlation Explorer (Players & Teams)")
    st.caption(
        "Cross any screen metric (X-axis) against any scoring or shot-quality metric (Y-axis). "
        "Descriptive OLS correlations only — not causal estimates."
    )

    c1, c2, c3 = st.columns([1.4, 1.1, 1.0])
    with c1:
        dataset_mode = st.selectbox(
            "Analysis scale",
            [
                "Players — Season (18 teams, 31–34 games)",
                "Teams — Season (18 teams, 31–34 games)",
                "Players — 25 fps sample (10 games, xP & ΔxP)",
                "Teams — 25 fps sample (10 games, xP & ΔxP)",
            ],
            key="corr_scope",
        )
    with c2:
        show_reg = st.checkbox("Show OLS line + Pearson r / R²", value=True, key="corr_ols")
    with c3:
        show_labels = st.checkbox("Show point labels", value=True, key="corr_lbl")

    is_season = "Season" in dataset_mode
    is_player = "Players" in dataset_mode

    if is_season:
        base_df = season_players.copy() if is_player else season_teams.copy()
        gp_col = "games_played" if is_player else "team_games_approx"
        gp_safe = base_df[gp_col].replace(0, np.nan) if gp_col in base_df.columns else np.nan
        h_tot = base_df["handler_total_picks"].fillna(0)
        s_tot = base_df["screener_total_picks"].fillna(0)
        tot_p = h_tot + s_tot

        base_df["total_picks_per_game"] = tot_p / gp_safe
        base_df["picks_per_attempt"] = tot_p / base_df["attempts"].replace(0, np.nan)
        base_df["handler_share"] = h_tot / tot_p.replace(0, np.nan)
        base_df["drives_screen_share"] = (
            base_df.get("category_pick_rate", 0).fillna(0)
            + base_df.get("category_handoff_rate", 0).fillna(0)
            + base_df.get("category_off_ball_screen_rate", 0).fillna(0)
        )
        base_df["combined_screen_ppp"] = (
            base_df.get("handler_points", 0).fillna(0) + base_df.get("screener_points", 0).fillna(0)
        ) / tot_p.replace(0, np.nan)

        x_options = {
            "Direct picks involved / game (handler + screener)": "total_picks_per_game",
            "Direct picks per field-goal attempt": "picks_per_attempt",
            "Share of drives originating from screens": "drives_screen_share",
            "Handler picks / game": "handler_picks_per_game",
            "Screener picks / game": "screener_picks_per_game",
            "Handler share of picks": "handler_share",
            "Handler % vs Switch": "handler_share_vs_switch",
            "Screener % vs Drop (Soft)": "screener_share_vs_soft",
        }
        y_options = {
            "Weighted screen PPP (handler + screener)": "combined_screen_ppp",
            "Effective FG% (eFG%)": "efg_percentage",
            "Points per shot (PPS)": "points_per_shot",
            "Open / lightly contested shot rate": "open_or_light_rate",
            "Handler PPP": "handler_ppp",
            "Screener PPP": "screener_ppp",
            "3PA rate": "three_pa_rate",
        }
        label_col = "player_name" if is_player else "team_name"
        color_col = "team_name" if is_player else None
        vol_col = "attempts"
        slider_min, slider_max, default_min_vol = (20, 400, 80) if is_player else (1500, 2300, 1700)
    else:
        base_df = (
            _prepare_micro_player_metrics(df_shots, df_screens, rosters)
            if is_player
            else _prepare_micro_team_metrics(df_shots, df_screens, matches)
        )
        x_options = {
            "Total screens involved (25 fps)": "micro_total_screens_involved" if is_player else "micro_total_screens",
            "Screens used (beneficiary 25 fps)": "micro_screens_used" if is_player else "micro_onball_screens",
            "Screens set (screener 25 fps)": "micro_screens_set" if is_player else "micro_offball_screens",
            "Off-ball share of screens": "micro_offball_screen_share" if not is_player else "micro_onball_share_used",
            "Avg defender separation created (m)": "micro_sep_created_used_m" if is_player else "micro_sep_created_m",
            "Share of shots preceded by a screen": "micro_screened_shot_share",
        }
        y_options = {
            "Mean spatial xP": "micro_xp_mean",
            "Mean half-court ΔxP (vs matched ctrl)": "micro_delta_xp_mean",
            "Actual PPS": "micro_pps",
            "Shot making (PPS − xP)": "micro_pps_minus_xp",
            "Open / light contest rate": "micro_open_rate",
        }
        label_col = "player_name" if is_player else "team_name"
        color_col = "team_name" if is_player else None
        vol_col = "micro_shots"
        slider_min, slider_max, default_min_vol = (5, 80, 20) if is_player else (5, 80, 25)

    x_options = {k: v for k, v in x_options.items() if v in base_df.columns}
    y_options = {k: v for k, v in y_options.items() if v in base_df.columns}

    s1, s2, s3 = st.columns([1.4, 1.4, 1.0])
    with s1:
        x_label = st.selectbox("X-axis (screen metric)", list(x_options.keys()), key="corr_x")
    with s2:
        y_label = st.selectbox("Y-axis (scoring / shot quality)", list(y_options.keys()), key="corr_y")
    with s3:
        min_vol = st.slider(f"Min volume ({vol_col})", slider_min, slider_max, default_min_vol, key="corr_vol")

    x_col = x_options[x_label]
    y_col = y_options[y_label]
    plot_df = base_df[base_df[vol_col].fillna(0) >= min_vol].dropna(subset=[x_col, y_col]).copy()
    if len(plot_df) < 3:
        st.warning("Too few observations after volume filtering.")
        return

    x_vals = plot_df[x_col].to_numpy(dtype=float)
    y_vals = plot_df[y_col].to_numpy(dtype=float)
    r_val, p_val = stats.pearsonr(x_vals, y_vals)
    slope, intercept = np.polyfit(x_vals, y_vals, 1)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Players Included" if is_player else "Teams Included", f"{len(plot_df)}")
    m2.metric("Linear Correlation (r)", f"{r_val:+.3f}")
    m3.metric("Variance Explained (R²)", f"{r_val**2:.3f}")
    m4.metric("Statistical Significance (p)", f"{p_val:.4f}")

    if show_labels:
        x_n = (x_vals - np.min(x_vals)) / max(float(np.ptp(x_vals)), 1e-9)
        y_n = (y_vals - np.min(y_vals)) / max(float(np.ptp(y_vals)), 1e-9)
        priority = {int(np.argmin(x_vals)), int(np.argmax(x_vals)), int(np.argmin(y_vals)), int(np.argmax(y_vals))}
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
        color_discrete_sequence=[SLATE, ORANGE, "#0D9488", "#0369A1", "#D97706", "#64748B", "#DC2626", "#4F46E5"],
        template="plotly_white",
        height=500,
    )
    if show_labels:
        fig.update_traces(textposition="top center", textfont=dict(size=10, color=SLATE))
    if show_reg:
        xs_line = np.linspace(float(np.min(x_vals)), float(np.max(x_vals)), 50)
        fig.add_trace(go.Scatter(
            x=xs_line,
            y=slope * xs_line + intercept,
            mode="lines",
            name=f"OLS (r={r_val:+.3f}, R²={r_val**2:.3f})",
            line=dict(color=ORANGE, width=2.2, dash="dash"),
        ))

    apply_editorial_plotly_layout(
        fig,
        height=500,
        xaxis_title=x_label,
        yaxis_title=y_label,
        margin=dict(l=30, r=20, t=30, b=35),
    )
    st.plotly_chart(fig, width="stretch")
