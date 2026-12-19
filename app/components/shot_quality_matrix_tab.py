"""Shot Quality vs. Shot Making 4-Quadrant Matrix (aligned Points-Per-Shot scale)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.theme import (
    BLUE,
    COURT_LINE,
    GREEN_INK,
    INK,
    ORANGE,
    RED,
    SLATE,
    TEAL,
    apply_editorial_plotly_layout,
)

ROLE_LABELS: dict[str, str | None] = {
    "All (post-screen shots)": None,
    "Ball Handler (beneficiary)": "beneficiary",
    "Screener": "screener",
    "Kickout Teammate (after pass)": "kickout_teammate",
}

MACRO_ZONES: list[str] = [
    "restricted_area",
    "paint_non_ra",
    "mid_range",
    "corner_3",
    "above_break_3",
]


@st.cache_data(show_spinner=False)
def prepare_micro_matrix_data(
    df_delayed: pd.DataFrame,
    rosters: pd.DataFrame,
    matches: pd.DataFrame,
    entity: str,
    role_filter: str | None,
    eb_prior_k: float = 20.0,
) -> pd.DataFrame:
    """Aggregate Micro Shot Quality (25 fps spatial xP) vs Shot Making (PPS - xP) on FIBA FGA."""
    sub = df_delayed[df_delayed["has_screen"].astype(bool)].copy()
    if "in_half_court" in sub.columns:
        sub = sub[sub["in_half_court"].astype(bool)]
    if role_filter is not None:
        sub = sub[sub["shooter_screen_role"] == role_filter]
    sub = sub[sub["is_fiba_fga"].astype(bool)].copy()
    if sub.empty:
        return pd.DataFrame()

    if entity in ("Players", "Joueurs"):
        p_map = rosters.drop_duplicates("playerId").set_index("playerId")["playerName"].to_dict()
        t_map = rosters.drop_duplicates("playerId").set_index("playerId")["teamName"].to_dict()
        grp = sub.groupby("shooterId", as_index=False).agg(
            volume=("id", "count"),
            shot_quality=("xp", "mean"),
            pps_real=("points_field", "mean"),
            delta_xp=("delta_xp", "mean"),
        ).rename(columns={"shooterId": "entity_id"})
        grp["label"] = grp["entity_id"].map(p_map).fillna(grp["entity_id"].astype(str))
        grp["team_name"] = grp["entity_id"].map(t_map).fillna("Unknown")
    else:
        t_map = {}
        for m in matches.itertuples(index=False):
            t_map[int(m.home_team["id"])] = str(m.home_team["name"])
            t_map[int(m.away_team["id"])] = str(m.away_team["name"])
        grp = sub.groupby("offTeamId", as_index=False).agg(
            volume=("id", "count"),
            shot_quality=("xp", "mean"),
            pps_real=("points_field", "mean"),
            delta_xp=("delta_xp", "mean"),
        ).rename(columns={"offTeamId": "entity_id"})
        grp["label"] = grp["entity_id"].map(t_map).fillna(grp["entity_id"].astype(str))
        grp["team_name"] = grp["label"]

    grp["shot_making"] = grp["pps_real"] - grp["shot_quality"]
    # Empirical Bayes shrinkage of Shot Making toward 0.0 (neutral finishing) for small samples
    n = grp["volume"].astype(float)
    grp["eb_shot_making"] = (n * grp["shot_making"]) / (n + eb_prior_k)
    return grp


@st.cache_data(show_spinner=False)
def prepare_macro_matrix_data(
    season_df: pd.DataFrame,
    entity: str,
) -> pd.DataFrame:
    """Compute Macro Shot Quality (zone-based Expected PPS = 2 × exp eFG%) vs Shot Making (PPS - xPPS).

    Aligned onto the **exact same Points-Per-Shot (PPS) scale** as the Micro tracking view.
    """
    df = season_df.copy()
    zone_lg_pps: dict[str, float] = {}
    for z in MACRO_ZONES:
        att_col = f"zone_{z}_attempts"
        pts_col = f"zone_{z}_total_points"
        if att_col in df.columns and pts_col in df.columns:
            tot_att = float(df[att_col].sum())
            tot_pts = float(df[pts_col].sum())
            zone_lg_pps[z] = (tot_pts / tot_att) if tot_att > 0 else 1.00

    num = np.zeros(len(df), dtype=float)
    den = np.zeros(len(df), dtype=float)
    for z, lg_pps in zone_lg_pps.items():
        att = df[f"zone_{z}_attempts"].fillna(0.0).to_numpy(dtype=float)
        num += att * lg_pps
        den += att

    expected_pps = np.where(den > 0, num / den, np.nan)
    actual_pps = (
        df["points_per_shot"].to_numpy(dtype=float)
        if "points_per_shot" in df.columns
        else 2.0 * df["efg_percentage"].to_numpy(dtype=float)
    )
    df["shot_quality"] = expected_pps  # Zone-based Expected PPS (xPPS)
    df["pps_real"] = actual_pps
    df["shot_making"] = actual_pps - expected_pps
    df["eb_shot_making"] = df["shot_making"]  # High season volume -> minimal shrinkage
    df["volume"] = df["attempts"].fillna(0).astype(int)

    df["label"] = df["player_name"] if entity in ("Players", "Joueurs") else df["team_name"]
    out = df[df["shot_quality"].notna() & df["shot_making"].notna() & (df["volume"] > 0)].copy()
    return out[["label", "team_name", "volume", "shot_quality", "pps_real", "shot_making", "eb_shot_making"]]


def _build_quadrant_figure(
    df_plot: pd.DataFrame,
    x_label: str,
    y_label: str,
    y_col: str,
    focus_label: str,
    title: str,
    ref_mode: str = "League median",
) -> go.Figure:
    """Build 4-quadrant Plotly scatter on a consistent PPS scale."""
    x_ref = float(df_plot["shot_quality"].median() if ref_mode == "League median" else df_plot["shot_quality"].mean())
    y_ref = 0.0

    y_vals = df_plot[y_col].to_numpy(dtype=float)
    x_vals = df_plot["shot_quality"].to_numpy(dtype=float)
    quads = np.where(
        (x_vals >= x_ref) & (y_vals >= y_ref),
        "1. High Quality + Strong Finishing",
        np.where(
            (x_vals >= x_ref) & (y_vals < y_ref),
            "2. High Quality, Cold Finishing",
            np.where(
                (x_vals < x_ref) & (y_vals >= y_ref),
                "3. Tough Shots, Hot Finishing",
                "4. Low Quality + Cold Finishing",
            ),
        ),
    )
    df_plot = df_plot.copy()
    df_plot["quadrant"] = quads

    q_colors = {
        "1. High Quality + Strong Finishing": TEAL,
        "2. High Quality, Cold Finishing": ORANGE,
        "3. Tough Shots, Hot Finishing": BLUE,
        "4. Low Quality + Cold Finishing": RED,
    }

    fig = go.Figure()
    x_min, x_max = float(df_plot["shot_quality"].min()), float(df_plot["shot_quality"].max())
    y_min, y_max = float(df_plot[y_col].min()), float(df_plot[y_col].max())
    x_pad = max(0.04, (x_max - x_min) * 0.14)
    y_pad = max(0.06, (y_max - y_min) * 0.16)
    x0, x1 = x_min - x_pad, x_max + x_pad
    y0, y1 = min(y_min - y_pad, -0.08), max(y_max + y_pad, 0.08)

    shapes = [
        dict(type="rect", x0=x_ref, x1=x1, y0=y_ref, y1=y1, fillcolor="rgba(13,148,136,0.055)", line_width=0, layer="below"),
        dict(type="rect", x0=x_ref, x1=x1, y0=y0, y1=y_ref, fillcolor="rgba(234,88,12,0.055)", line_width=0, layer="below"),
        dict(type="rect", x0=x0, x1=x_ref, y0=y_ref, y1=y1, fillcolor="rgba(3,105,161,0.05)", line_width=0, layer="below"),
        dict(type="rect", x0=x0, x1=x_ref, y0=y0, y1=y_ref, fillcolor="rgba(220,38,38,0.05)", line_width=0, layer="below"),
    ]

    for q_name, color in q_colors.items():
        sub_q = df_plot[(df_plot["quadrant"] == q_name) & (df_plot["label"] != focus_label)]
        if sub_q.empty:
            continue
        sizes = np.clip(np.sqrt(sub_q["volume"].to_numpy()) * 2.4, 8, 28)
        fig.add_trace(go.Scatter(
            x=sub_q["shot_quality"],
            y=sub_q[y_col],
            mode="markers+text" if len(df_plot) <= 25 else "markers",
            name=q_name,
            text=sub_q["label"] if len(df_plot) <= 25 else None,
            textposition="top center",
            textfont=dict(size=9.5, color=SLATE),
            marker=dict(size=sizes, color=color, opacity=0.84, line=dict(width=1, color="#FFFFFF")),
            customdata=np.stack([sub_q["label"], sub_q["team_name"], sub_q["volume"], sub_q["pps_real"], sub_q["shot_making"]], axis=1),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                "FGA volume: %{customdata[2]}<br>"
                "Shot Quality (PPS): %{x:.3f}<br>"
                "Actual PPS: %{customdata[3]:.3f}<br>"
                "Raw Shot Making (PPS − SQ): %{customdata[4]:+.3f}<br>"
                f"{y_label}: %{{y:+.3f}}<extra></extra>"
            ),
        ))

    if focus_label != "None":
        foc = df_plot[df_plot["label"] == focus_label]
        if not foc.empty:
            fig.add_trace(go.Scatter(
                x=foc["shot_quality"],
                y=foc[y_col],
                mode="markers+text",
                name=f"Focus: {focus_label}",
                text=foc["label"],
                textposition="top center",
                textfont=dict(size=12, color=ORANGE, family="Inter"),
                marker=dict(size=19, color=ORANGE, symbol="star", line=dict(width=1.6, color=INK)),
                customdata=np.stack([foc["label"], foc["team_name"], foc["volume"], foc["pps_real"], foc["shot_making"]], axis=1),
                hovertemplate=(
                    "<b>★ %{customdata[0]}</b> (%{customdata[1]})<br>"
                    "FGA volume: %{customdata[2]}<br>"
                    "Shot Quality (PPS): %{x:.3f}<br>"
                    "Actual PPS: %{customdata[3]:.3f}<br>"
                    f"{y_label}: %{{y:+.3f}}<extra></extra>"
                ),
            ))

    fig.add_vline(x=x_ref, line_dash="dash", line_color=COURT_LINE, line_width=1.2)
    fig.add_hline(y=y_ref, line_dash="dash", line_color=COURT_LINE, line_width=1.2)

    annotations = [
        dict(x=x1 - x_pad * 0.08, y=y1 - y_pad * 0.08, text="<b>High Quality + Strong Finishing</b>", showarrow=False, xanchor="right", yanchor="top", font=dict(color=GREEN_INK, size=10.8)),
        dict(x=x1 - x_pad * 0.08, y=y0 + y_pad * 0.08, text="<b>High Quality, Cold Finishing</b>", showarrow=False, xanchor="right", yanchor="bottom", font=dict(color="#C2410C", size=10.8)),
        dict(x=x0 + x_pad * 0.08, y=y1 - y_pad * 0.08, text="<b>Tough Shots, Hot Finishing</b>", showarrow=False, xanchor="left", yanchor="top", font=dict(color=BLUE, size=10.8)),
        dict(x=x0 + x_pad * 0.08, y=y0 + y_pad * 0.08, text="<b>Low Quality + Cold Finishing</b>", showarrow=False, xanchor="left", yanchor="bottom", font=dict(color=RED, size=10.8)),
    ]

    apply_editorial_plotly_layout(
        fig,
        title=title,
        height=560,
        xaxis_title=x_label,
        yaxis_title=y_label,
        shapes=shapes,
        annotations=annotations,
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=54, b=80),
    )
    fig.update_xaxes(range=[x0, x1])
    fig.update_yaxes(range=[y0, y1])
    return fig


def render_shot_quality_matrix_tab(
    df_delayed: pd.DataFrame,
    season_players: pd.DataFrame,
    season_teams: pd.DataFrame,
    rosters: pd.DataFrame,
    matches: pd.DataFrame,
) -> None:
    """Render Shot Quality vs. Shot Making Matrix on unified Points-Per-Shot scale."""
    st.subheader("Shot Quality vs. Shot Making (Unified Points-Per-Shot Scale)")
    st.caption(
        "Both scopes now share the **exact same Points-Per-Shot (PPS) scale**: "
        "**Micro (10 games @ 25 fps, half-court post-screen)** uses our pure spatial `xP` model, while "
        "**Macro (18 teams, 31–34 games/team)** uses zone-based league-average Expected PPS (`xPPS = 2 × expected eFG%`). "
        "Micro players use Empirical Bayes shrinkage (`k = 20`) to dampen small-sample shooting noise."
    )

    c1, c2, c3, c4 = st.columns([1.3, 0.9, 1.1, 0.9])
    with c1:
        scope = st.selectbox(
            "Scope",
            ["Micro 25 fps (10 games — post-screen xP)", "Season Macro (18 teams, 31–34 games — zone xPPS)"],
            key="tab5_scope",
        )
    with c2:
        entity = st.radio("Entity", ["Teams", "Players"], horizontal=True, key="tab5_entity")
    with c3:
        is_micro = scope.startswith("Micro")
        role_choice = st.selectbox(
            "Post-screen role",
            list(ROLE_LABELS.keys()),
            disabled=not is_micro,
            key="tab5_role",
        )
    with c4:
        ref_mode = st.selectbox("X reference line", ["League median", "League mean"], key="tab5_ref")

    if is_micro:
        df_m = prepare_micro_matrix_data(
            df_delayed=df_delayed,
            rosters=rosters,
            matches=matches,
            entity=entity,
            role_filter=ROLE_LABELS[role_choice],
            eb_prior_k=20.0,
        )
        x_label = "Shot Quality — Spatial xP (pts/shot)"
        use_eb = st.checkbox("Use Empirical Bayes shrinkage for Shot Making (k = 20 pseudo-shots)", value=(entity == "Players"), key="tab5_use_eb")
        y_col = "eb_shot_making" if use_eb else "shot_making"
        y_label = "EB-Shrunk Shot Making (PPS − xP)" if use_eb else "Raw Shot Making (PPS − xP)"
        default_min = 25 if entity == "Teams" else 20
    else:
        src_df = season_players if entity == "Players" else season_teams
        df_m = prepare_macro_matrix_data(src_df, entity=entity)
        x_label = "Shot Quality — Zone-Based Expected PPS (xPPS, pts/shot)"
        y_col = "shot_making"
        y_label = "Shot Making (Actual PPS − Zone xPPS)"
        default_min = 500 if entity == "Teams" else 120

    if df_m.empty:
        st.warning("No data available for this filter combination.")
        return

    max_vol = int(df_m["volume"].max())
    s1, s2 = st.columns([1.2, 1.2])
    with s1:
        min_vol = st.slider(
            "Minimum FGA volume",
            min_value=1,
            max_value=max(2, max_vol),
            value=min(default_min, max(1, max_vol)),
            key="tab5_min_vol",
        )
    df_filt = df_m[df_m["volume"] >= min_vol].copy()

    with s2:
        focus_opts = ["None"] + sorted(df_filt["label"].unique().tolist())
        focus_label = st.selectbox("Highlight entity", options=focus_opts, key="tab5_focus")

    if df_filt.empty:
        st.warning("No entities exceed the selected minimum FGA volume.")
        return

    if is_micro and entity == "Players" and min_vol < 30:
        st.caption("⚠️ Micro player samples under ~30 FGA carry high shooting variance; interpret with EB shrinkage.")

    fig = _build_quadrant_figure(
        df_plot=df_filt,
        x_label=x_label,
        y_label=y_label,
        y_col=y_col,
        focus_label=focus_label,
        title=f"Shot Quality vs. Shot Making — {entity} ({'10 games @ 25 fps' if is_micro else 'Season aggregates'})",
        ref_mode=ref_mode,
    )
    st.plotly_chart(fig, width="stretch")

    with st.expander("Detailed table"):
        show_cols = ["label", "team_name", "volume", "shot_quality", "pps_real", "shot_making", "eb_shot_making"]
        st.dataframe(
            df_filt[show_cols].sort_values(y_col, ascending=False).rename(columns={
                "label": "Entity",
                "team_name": "Team",
                "volume": "FGA",
                "shot_quality": "Shot Quality (PPS)",
                "pps_real": "Actual PPS",
                "shot_making": "Raw (PPS−SQ)",
                "eb_shot_making": "EB-Shrunk (PPS−SQ)",
            }).style.format({
                "Shot Quality (PPS)": "{:.3f}",
                "Actual PPS": "{:.3f}",
                "Raw (PPS−SQ)": "{:+.3f}",
                "EB-Shrunk (PPS−SQ)": "{:+.3f}",
            }),
            width="stretch",
            hide_index=True,
        )
