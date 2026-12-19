"""Contextual FIBA Half-Court Shot & Screen Explorer (mplbasketball + Plotly)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mplbasketball import Court


def _build_lookup_maps(rosters: pd.DataFrame, matches: pd.DataFrame) -> tuple[dict[int, str], dict[int, str]]:
    """Build player_id -> playerName and team_id -> teamName maps."""
    p_map = rosters.drop_duplicates("playerId").set_index("playerId")["playerName"].to_dict()
    t_map: dict[int, str] = {}
    for m in matches.itertuples(index=False):
        t_map[int(m.home_team["id"])] = str(m.home_team["name"])
        t_map[int(m.away_team["id"])] = str(m.away_team["name"])
    return p_map, t_map


def _plot_fiba_half_court_shots(
    df_filt: pd.DataFrame,
    color_mode: str,
    show_screen_links: bool,
) -> plt.Figure:
    """Render filtered shots and vectorized screen-origin vectors on a FIBA half-court (meters)."""
    court = Court(court_type="fiba", origin="center", units="m")
    fig, ax = plt.subplots(figsize=(9.2, 6.8), dpi=135)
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
        ax.text(-7.0, 0.0, "No shots match the current filters", color="#f8fafc", ha="center", va="center", fontsize=12)
        return fig

    if show_screen_links:
        screened = df_filt[df_filt["has_screen"] & df_filt["screen_x_m"].notna()].head(300)
        if not screened.empty:
            sx = screened["screen_x_m"].to_numpy(dtype=float)
            sy = screened["screen_y_m"].to_numpy(dtype=float)
            lx = screened["loc_x_m"].to_numpy(dtype=float)
            ly = screened["loc_y_m"].to_numpy(dtype=float)
            segs = np.stack([np.column_stack([sx, sy]), np.column_stack([lx, ly])], axis=1)
            ax.add_collection(LineCollection(segs, colors="#38bdf8", alpha=0.32, linewidths=0.9, linestyles="--", zorder=2))
            ax.scatter(sx, sy, marker="^", s=26, color="#38bdf8", alpha=0.55, edgecolors="none", zorder=3)

    made = df_filt["outcome"].fillna(False).astype(bool).to_numpy()
    if color_mode in ("ΔxP (vs matched ctrl)", "Gain ΔxP"):
        vals = df_filt["delta_xp"].fillna(0.0).to_numpy()
        vmax = max(0.25, float(np.nanquantile(np.abs(vals), 0.95))) if len(vals) else 0.25
        sc_made = ax.scatter(df_filt.loc[made, "loc_x_m"], df_filt.loc[made, "loc_y_m"], c=vals[made], cmap="RdYlGn", vmin=-vmax, vmax=vmax, marker="o", s=60, edgecolors="#ffffff", linewidths=0.7, alpha=0.9, zorder=5)
        ax.scatter(df_filt.loc[~made, "loc_x_m"], df_filt.loc[~made, "loc_y_m"], c=vals[~made], cmap="RdYlGn", vmin=-vmax, vmax=vmax, marker="X", s=50, edgecolors="#0f172a", linewidths=0.5, alpha=0.75, zorder=4)
        cbar = fig.colorbar(sc_made, ax=ax, fraction=0.036, pad=0.02)
        cbar.set_label("ΔxP (vs matched unscreened controls)", color="#e2e8f0", fontsize=9)
        cbar.ax.yaxis.set_tick_params(color="#e2e8f0", labelcolor="#e2e8f0")
    elif color_mode == "Expected Points (xP)":
        vals = df_filt["xp"].to_numpy()
        sc_made = ax.scatter(df_filt.loc[made, "loc_x_m"], df_filt.loc[made, "loc_y_m"], c=vals[made], cmap="viridis", vmin=0.5, vmax=1.6, marker="o", s=60, edgecolors="#ffffff", linewidths=0.7, alpha=0.9, zorder=5)
        ax.scatter(df_filt.loc[~made, "loc_x_m"], df_filt.loc[~made, "loc_y_m"], c=vals[~made], cmap="viridis", vmin=0.5, vmax=1.6, marker="X", s=50, edgecolors="#0f172a", linewidths=0.5, alpha=0.75, zorder=4)
        cbar = fig.colorbar(sc_made, ax=ax, fraction=0.036, pad=0.02)
        cbar.set_label("Spatial xP (expected points)", color="#e2e8f0", fontsize=9)
        cbar.ax.yaxis.set_tick_params(color="#e2e8f0", labelcolor="#e2e8f0")
    else:
        ax.scatter(df_filt.loc[made, "loc_x_m"], df_filt.loc[made, "loc_y_m"], c="#22c55e", marker="o", s=58, edgecolors="#ffffff", linewidths=0.6, alpha=0.88, zorder=5)
        ax.scatter(df_filt.loc[~made, "loc_x_m"], df_filt.loc[~made, "loc_y_m"], c="#ef4444", marker="X", s=50, edgecolors="#0f172a", linewidths=0.5, alpha=0.75, zorder=4)

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#94a3b8", markeredgecolor="#ffffff", markersize=8, label="Made"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="#94a3b8", markeredgecolor="#0f172a", markersize=8, label="Miss"),
    ]
    if show_screen_links:
        legend_handles.append(Line2D([0], [0], marker="^", color="#38bdf8", linestyle="--", markersize=7, label="Screen origin (25 fps)"))
    ax.legend(handles=legend_handles, loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
    ax.set_title(f"FIBA Half-Court (28 m × 15 m | 3pt 6.75 m / 6.60 m) — {len(df_filt)} shots", color="#f8fafc", fontsize=11, pad=10)
    fig.tight_layout()
    return fig


def render_shot_screen_explorer(
    df_shots: pd.DataFrame,
    df_screens: pd.DataFrame,
    rosters: pd.DataFrame,
    matches: pd.DataFrame,
) -> None:
    """Render FIBA Shot & Screen Explorer UI."""
    st.markdown("#### FIBA Half-Court Shot & Screen Explorer")
    st.caption("Spatial distribution of shots and 25 fps detected screens across the 10 Liga ACB tracked games.")

    p_map, t_map = _build_lookup_maps(rosters, matches)
    sc_coords = df_screens[["chanceId", "frame", "x_m", "y_m"]].rename(
        columns={"frame": "screen_frame", "x_m": "screen_x_m", "y_m": "screen_y_m"}
    )
    df = df_shots.merge(sc_coords.drop_duplicates(["chanceId", "screen_frame"]), on=["chanceId", "screen_frame"], how="left")
    df["shooter_name"] = df["shooterId"].map(p_map).fillna(df["shooterId"].astype(str))
    df["screener_name"] = df["screener_id"].map(lambda x: p_map.get(int(x), str(int(x))) if pd.notna(x) else "None")
    df["off_team_name"] = df["offTeamId"].map(t_map).fillna(df["offTeamId"].astype(str))
    df["def_team_name"] = df["defTeamId"].map(t_map).fillna(df["defTeamId"].astype(str))

    with st.expander("Tactical & contextual filters", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            sel_off_team = st.selectbox("Offense", ["All"] + sorted(df["off_team_name"].unique().tolist()), key="exp_off_team")
            sel_def_team = st.selectbox("Defense", ["All"] + sorted(df["def_team_name"].unique().tolist()), key="exp_def_team")
        with c2:
            sub_p = df if sel_off_team == "All" else df[df["off_team_name"] == sel_off_team]
            sel_shooter = st.selectbox("Shooter", ["All"] + sorted(sub_p["shooter_name"].unique().tolist()), key="exp_shooter")
            sel_stype = st.selectbox("Screen subtype", ["All"] + sorted(df["screen_subtype"].unique().tolist()), key="exp_stype")
        with c3:
            sel_cov = st.selectbox("Defensive coverage", ["All"] + sorted(df["screen_coverage"].unique().tolist()), key="exp_cov")
            sel_role = st.selectbox("Shooter role", ["All"] + sorted(df["shooter_screen_role"].unique().tolist()), key="exp_role")
        with c4:
            dist_range = st.slider("Hoop distance (m)", 0.0, 15.0, (0.0, 12.0), step=0.25, key="exp_dist")
            sc_range = st.slider("Shot clock (s)", 0.0, 24.0, (0.0, 24.0), step=0.5, key="exp_sc")

        c5, c6, c7 = st.columns([1.2, 1.2, 0.8])
        with c5:
            sel_phase = st.selectbox("Game phase", ["Half-court only", "All phases", "Transition / Early Offense"], key="exp_phase")
        with c6:
            color_mode = st.selectbox("Point color", ["ΔxP (vs matched ctrl)", "Expected Points (xP)", "Made / Miss"], key="exp_color")
        with c7:
            show_links = st.checkbox("Screen vectors", value=True, key="exp_links")

    mask = df["dist_hoop_m"].between(dist_range[0], dist_range[1]) & df["shot_clock"].fillna(12.0).between(sc_range[0], sc_range[1])
    if sel_off_team != "All":
        mask &= df["off_team_name"] == sel_off_team
    if sel_def_team != "All":
        mask &= df["def_team_name"] == sel_def_team
    if sel_shooter != "All":
        mask &= df["shooter_name"] == sel_shooter
    if sel_stype != "All":
        mask &= df["screen_subtype"] == sel_stype
    if sel_cov != "All":
        mask &= df["screen_coverage"] == sel_cov
    if sel_role != "All":
        mask &= df["shooter_screen_role"] == sel_role
    if sel_phase == "Half-court only" and "game_phase" in df.columns:
        mask &= df["game_phase"] == "Jeu placé"
    elif sel_phase == "Transition / Early Offense" and "game_phase" in df.columns:
        mask &= df["game_phase"] == "Transition / Early Offense"

    df_filt = df[mask].copy()
    fga_filt = df_filt[df_filt["is_fiba_fga"].astype(bool)] if "is_fiba_fga" in df_filt.columns else df_filt
    scr_sub = df_filt[df_filt["has_screen"] & df_filt["delta_xp"].notna()].copy()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filtered shots", f"{len(df_filt)}", f"{int(df_filt['has_screen'].sum())} screened")
    k2.metric("Mean spatial xP", f"{df_filt['xp'].mean():.3f}" if len(df_filt) else "—")
    k3.metric("Actual PPS (FIBA FGA)", f"{fga_filt['points_scored'].mean():.3f}" if len(fga_filt) else "—")
    k4.metric("Half-court ΔxP (screened)", f"{scr_sub['delta_xp'].mean():+.3f}" if len(scr_sub) else "—")

    col_court, col_stats = st.columns([1.25, 1.0])
    with col_court:
        fig = _plot_fiba_half_court_shots(df_filt, color_mode, show_links)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with col_stats:
        st.markdown("**xP vs. Actual FIBA PPS by Coverage (N ≥ 30 solid)**")
        if len(scr_sub) > 0:
            fga_col = scr_sub["is_fiba_fga"].astype(bool) if "is_fiba_fga" in scr_sub.columns else pd.Series(True, index=scr_sub.index)
            cov_rows = []
            for cov, grp in scr_sub.groupby("screen_coverage"):
                g_fga = grp[fga_col.loc[grp.index]]
                n_g = len(grp)
                se = float(grp["delta_xp"].std(ddof=1) / np.sqrt(n_g)) if n_g > 1 else 0.0
                cov_rows.append({
                    "Coverage": f"{cov} (N={n_g})" + ("" if n_g >= 30 else " ⚠️"),
                    "N": n_g,
                    "xP": float(grp["xp"].mean()),
                    "PPS": float(g_fga["points_scored"].mean()) if len(g_fga) else 0.0,
                    "ΔxP": float(grp["delta_xp"].mean()),
                    "err": 1.96 * se,
                })
            cov_df = pd.DataFrame(cov_rows).sort_values("N", ascending=False)
            bar_fig = go.Figure()
            bar_fig.add_trace(go.Bar(name="Spatial xP", x=cov_df["Coverage"], y=cov_df["xP"], marker_color="#38bdf8"))
            bar_fig.add_trace(go.Bar(name="Actual PPS (FIBA FGA)", x=cov_df["Coverage"], y=cov_df["PPS"], marker_color="#10b981"))
            bar_fig.update_layout(barmode="group", height=290, margin=dict(l=20, r=15, t=25, b=40), yaxis_title="Points / shot", template="plotly_dark", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
            st.plotly_chart(bar_fig, width="stretch")

            st.markdown("**Shot-Type Mix by Coverage (%)**")
            scr_sub["shot_bucket"] = np.where(
                scr_sub["in_paint"].astype(bool) | scr_sub["in_ra"].astype(bool),
                "Paint / Rim",
                np.where(~scr_sub["three"].astype(bool), "Mid-Range", np.where(scr_sub["is_corner_3"].astype(bool), "Corner 3", "Above-the-Break 3")),
            )
            ct = pd.crosstab(scr_sub["screen_coverage"], scr_sub["shot_bucket"])
            ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
            stk = go.Figure()
            for b_name, col in [("Paint / Rim", "#22c55e"), ("Mid-Range", "#f59e0b"), ("Corner 3", "#fbbf24"), ("Above-the-Break 3", "#38bdf8")]:
                if b_name in ct_pct.columns:
                    stk.add_trace(go.Bar(name=b_name, x=ct_pct.index.tolist(), y=ct_pct[b_name], marker_color=col))
            stk.update_layout(barmode="stack", height=250, margin=dict(l=20, r=15, t=20, b=35), yaxis_title="Share (%)", yaxis_range=[0, 100], template="plotly_dark", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
            st.plotly_chart(stk, width="stretch")
        else:
            st.info("No half-court screened shots match these filters.")
