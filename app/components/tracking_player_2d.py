"""25 fps Tracking Sequence Film Room with Screen & Shot Overlays."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    HALF_LENGTH_M,
    HALF_WIDTH_M,
    HOOP_X_M,
    PAINT_X_MAX_M,
    PAINT_Y_HALF_M,
    PROCESSED_DIR,
    RA_RADIUS_M,
    THREE_PT_ARC_BREAK_X_M,
    THREE_PT_CORNER_Y_M,
    THREE_PT_RADIUS_M,
)


def _fiba_court_shapes(oriented_half: bool = False) -> list[dict]:
    """Build exact light editorial FIBA court shapes in meters (origin at court center)."""
    shapes: list[dict] = []
    line_style = dict(color="#94A3B8", width=1.8)

    shapes.append(dict(type="rect", x0=-HALF_LENGTH_M, y0=-HALF_WIDTH_M, x1=0.0 if oriented_half else HALF_LENGTH_M, y1=HALF_WIDTH_M, line=line_style))
    shapes.append(dict(type="line", x0=0.0, y0=-HALF_WIDTH_M, x1=0.0, y1=HALF_WIDTH_M, line=line_style))
    shapes.append(dict(type="circle", x0=-1.8, y0=-1.8, x1=1.8, y1=1.8, line=line_style))

    sides = [-1.0] if oriented_half else [-1.0, 1.0]
    for sgn in sides:
        hx = sgn * abs(HOOP_X_M)
        bx = sgn * (HALF_LENGTH_M - 1.20)
        shapes.append(dict(type="line", x0=bx, y0=-0.90, x1=bx, y1=0.90, line=dict(color="#334155", width=3)))
        shapes.append(dict(type="circle", x0=hx - 0.23, y0=-0.23, x1=hx + 0.23, y1=0.23, line=dict(color="#EA580C", width=2.5)))

        px_in = sgn * abs(PAINT_X_MAX_M)
        px_base = sgn * HALF_LENGTH_M
        shapes.append(dict(
            type="rect",
            x0=min(px_base, px_in),
            y0=-PAINT_Y_HALF_M,
            x1=max(px_base, px_in),
            y1=PAINT_Y_HALF_M,
            fillcolor="rgba(238, 242, 247, 0.85)",
            line=line_style,
        ))
        shapes.append(dict(type="circle", x0=px_in - 1.8, y0=-1.8, x1=px_in + 1.8, y1=1.8, line=line_style))

        theta_ra = np.linspace(-np.pi / 2, np.pi / 2, 30) if sgn < 0 else np.linspace(np.pi / 2, 3 * np.pi / 2, 30)
        ra_x = hx + RA_RADIUS_M * np.cos(theta_ra)
        ra_y = RA_RADIUS_M * np.sin(theta_ra)
        shapes.append(dict(type="path", path="M " + " L ".join(f"{x:.3f},{y:.3f}" for x, y in zip(ra_x, ra_y)), line=dict(color="#EA580C", width=1.6)))

        break_x = sgn * abs(THREE_PT_ARC_BREAK_X_M)
        shapes.append(dict(type="line", x0=px_base, y0=THREE_PT_CORNER_Y_M, x1=break_x, y1=THREE_PT_CORNER_Y_M, line=line_style))
        shapes.append(dict(type="line", x0=px_base, y0=-THREE_PT_CORNER_Y_M, x1=break_x, y1=-THREE_PT_CORNER_Y_M, line=line_style))

        ang_max = np.arcsin(THREE_PT_CORNER_Y_M / THREE_PT_RADIUS_M)
        thetas = np.linspace(-ang_max, ang_max, 60) if sgn < 0 else np.linspace(np.pi - ang_max, np.pi + ang_max, 60)
        arc_x = hx + THREE_PT_RADIUS_M * np.cos(thetas)
        arc_y = THREE_PT_RADIUS_M * np.sin(thetas)
        shapes.append(dict(type="path", path="M " + " L ".join(f"{x:.3f},{y:.3f}" for x, y in zip(arc_x, arc_y)), line=line_style))

    return shapes


@st.cache_resource(show_spinner=False)
def _load_chances() -> pd.DataFrame:
    """Load chances table once into Streamlit resource cache (single decorator)."""
    return pd.read_parquet(PROCESSED_DIR / "micro" / "chances.parquet")


@st.cache_resource(show_spinner=False)
def _load_game_tracking(game_id: int) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "tracking" / f"{game_id}.parquet")


def _shot_is_success(outcome: object) -> bool:
    if pd.isna(outcome):
        return False
    if isinstance(outcome, (bool, np.bool_)):
        return bool(outcome)
    if isinstance(outcome, (int, float, np.integer, np.floating)):
        return float(outcome) > 0
    return str(outcome).strip().lower() in {"1", "true", "made", "yes", "fgm", "success"}


def _build_25fps_animation(
    tr_seq: pd.DataFrame,
    seq_screens: pd.DataFrame,
    seq_shots: pd.DataFrame,
    p_map: dict[int, str],
    off_team_id: int,
    oriented_mode: bool,
    step_frames: int = 1,
    home_team_id: int | None = None,
    away_team_id: int | None = None,
    home_team_name: str = "Home",
    away_team_name: str = "Away",
    chance_home_score: int = 0,
    chance_away_score: int = 0,
) -> go.Figure:
    """Create Plotly 25 fps interactive animation of players, ball, trails, and detected screens."""
    x_col = "x_off_m" if oriented_mode else "x_m"
    y_col = "y_off_m" if oriented_mode else "y_m"

    frames_all = np.sort(tr_seq["frameIdx"].unique())
    frames_anim = frames_all[::step_frames]
    by_frame = {int(f): grp for f, grp in tr_seq.groupby("frameIdx", sort=False)}
    trail_len = 20

    # Pre-sort shots once for fast score lookup
    shots_sorted = seq_shots.sort_values("startFrame") if not seq_shots.empty else pd.DataFrame()
    shot_records = [
        (
            float(r.startFrame),
            _shot_is_success(r.outcome),
            int(getattr(r, "points_scored", getattr(r, "shot_value", 0)) or 0),
            int(r.offTeamId) if pd.notna(getattr(r, "offTeamId", np.nan)) else off_team_id,
        )
        for r in shots_sorted.itertuples(index=False)
        if pd.notna(getattr(r, "startFrame", np.nan))
    ] if not shots_sorted.empty else []

    def _score_at_frame(f_idx: int) -> tuple[int, int]:
        h_sc, a_sc = int(chance_home_score), int(chance_away_score)
        for sf, made, pts, stid in shot_records:
            if sf <= f_idx and made:
                if stid == home_team_id:
                    h_sc += pts
                elif stid == away_team_id:
                    a_sc += pts
        return h_sc, a_sc

    def _score_label(f_idx: int) -> str:
        h_sc, a_sc = _score_at_frame(f_idx)
        return f"SCORE {home_team_name} {h_sc} — {away_team_name} {a_sc}"

    def _frame_traces(f_idx: int) -> list[go.Scatter]:
        grp = by_frame[f_idx]
        players = grp[grp["entity_type"] != "ball"]
        off_p = players[players["teamId"] == off_team_id].sort_values("playerId")
        def_p = players[players["teamId"] != off_team_id].sort_values("playerId")
        ball = grp[grp["entity_type"] == "ball"]

        b_trail = tr_seq[
            (tr_seq["frameIdx"] >= f_idx - trail_len)
            & (tr_seq["frameIdx"] <= f_idx)
            & (tr_seq["entity_type"] == "ball")
        ].sort_values("frameIdx")

        act_sc = seq_screens[
            (seq_screens["frame"] >= f_idx - 15) & (seq_screens["frame"] <= f_idx + 15)
        ] if not seq_screens.empty else pd.DataFrame()

        sc_x, sc_y, sc_text, link_x, link_y = [], [], [], [], []
        if not act_sc.empty and not players.empty:
            p_lookup = players.set_index("playerId")
            for sr in act_sc.itertuples(index=False):
                sid, bid = int(sr.screenerId), int(sr.beneficiaryId)
                if sid in p_lookup.index and bid in p_lookup.index:
                    sx_p, sy_p = float(p_lookup.loc[sid, x_col]), float(p_lookup.loc[sid, y_col])
                    bx_p, by_p = float(p_lookup.loc[bid, x_col]), float(p_lookup.loc[bid, y_col])
                    sc_x.extend([sx_p, bx_p])
                    sc_y.extend([sy_p, by_p])
                    sc_text.extend([f"SCREENER: {sr.screen_subtype} ({sr.coverage})", f"BEN: {p_map.get(bid, str(bid))}"])
                    link_x.extend([sx_p, bx_p, None])
                    link_y.extend([sy_p, by_p, None])

        act_sh = seq_shots[
            (seq_shots["startFrame"] >= f_idx - 12) & (seq_shots["startFrame"] <= f_idx + 12)
        ] if not seq_shots.empty else pd.DataFrame()

        sh_x, sh_y, sh_txt, sh_colors, sh_symbols = [], [], [], [], []
        if not act_sh.empty:
            for r in act_sh.itertuples(index=False):
                sx_val = float(r.loc_x_m)
                if oriented_mode:
                    sx_val *= 1.0 if bool(getattr(r, "leftHoop", True)) else -1.0
                sh_x.append(sx_val)
                sh_y.append(float(r.loc_y_m))
                success = _shot_is_success(r.outcome)
                sh_h, sh_a = _score_at_frame(int(r.startFrame))
                xp_v = getattr(r, "xp", np.nan)
                dxp_v = getattr(r, "delta_xp", np.nan)
                xp_txt = f"xP={float(xp_v):.2f}" if pd.notna(xp_v) else "xP=—"
                dxp_txt = f"ΔxP={float(dxp_v):+.2f}" if pd.notna(dxp_v) else "ΔxP=—"
                sh_txt.append(f"{'MADE' if success else 'MISS'} | {xp_txt} | {dxp_txt}<br>Score {sh_h}-{sh_a}")
                sh_colors.append("#15803D" if success else "#DC2626")
                sh_symbols.append("circle" if success else "x")

        off_hover = [
            f"{p_map.get(int(pid), str(pid))} (#{jrs})<br>Speed: {spd:.2f} m/s"
            for pid, jrs, spd in zip(off_p["playerId"], off_p["jersey"], off_p["speed_mps"])
        ]
        def_hover = [
            f"{p_map.get(int(pid), str(pid))} (#{jrs})<br>Speed: {spd:.2f} m/s"
            for pid, jrs, spd in zip(def_p["playerId"], def_p["jersey"], def_p["speed_mps"])
        ]
        ball_size = float(np.clip(10 + 3.5 * ball["z_m"].iloc[0], 9, 24)) if not ball.empty else 12

        return [
            go.Scatter(x=b_trail[x_col], y=b_trail[y_col], mode="lines", line=dict(color="rgba(234, 88, 12, 0.45)", width=2), name="Ball trail", hoverinfo="skip"),
            go.Scatter(x=link_x, y=link_y, mode="lines", line=dict(color="#EA580C", width=3.0, dash="dot"), name="Screen link", hoverinfo="skip"),
            go.Scatter(x=sc_x, y=sc_y, mode="markers+text", marker=dict(size=28, color="rgba(251, 146, 60, 0.22)", line=dict(color="#EA580C", width=2.2)), text=sc_text, textposition="top center", textfont=dict(color="#C2410C", size=11), name="Detected screen (25 fps)"),
            go.Scatter(x=off_p[x_col], y=off_p[y_col], mode="markers+text", marker=dict(size=18, color="#1E293B", line=dict(color="#FFFFFF", width=1.5)), text=off_p["jersey"], textposition="middle center", textfont=dict(color="#FFFFFF", size=10, family="Inter"), hovertext=off_hover, hoverinfo="text", name="Offense"),
            go.Scatter(x=def_p[x_col], y=def_p[y_col], mode="markers+text", marker=dict(size=18, color="#DC2626", line=dict(color="#FFFFFF", width=1.5)), text=def_p["jersey"], textposition="middle center", textfont=dict(color="#FFFFFF", size=10, family="Inter"), hovertext=def_hover, hoverinfo="text", name="Defense"),
            go.Scatter(x=ball[x_col], y=ball[y_col], mode="markers", marker=dict(size=ball_size, color="#EA580C", line=dict(color="#0F172A", width=1.2)), name="Ball", hovertext=[f"Ball z={ball['z_m'].iloc[0]:.2f} m"] if not ball.empty else [], hoverinfo="text"),
            go.Scatter(x=sh_x, y=sh_y, mode="markers+text", marker=dict(size=24, symbol=sh_symbols, color=sh_colors, line=dict(color="#FFFFFF", width=1.5)), text=sh_txt, textposition="bottom center", textfont=dict(color="#0F172A", size=11), name="Shot (green=made, red=miss)"),
        ]

    init_traces = _frame_traces(int(frames_anim[0]))
    plotly_frames: list[go.Frame] = []
    for f_idx in frames_anim:
        grp_f = by_frame[int(f_idx)]
        gc = float(grp_f["gameClock"].iloc[0])
        sc = grp_f["shotClock"].iloc[0]
        sc_str = f"{sc:.1f}s" if pd.notna(sc) else "—"
        plotly_frames.append(go.Frame(
            data=_frame_traces(int(f_idx)),
            name=str(int(f_idx)),
            layout=go.Layout(title_text=f"Frame {int(f_idx)} | {_score_label(int(f_idx))} | GameClock: {gc:.1f}s | ShotClock: {sc_str}"),
        ))

    fig = go.Figure(data=init_traces, frames=plotly_frames)
    x_range = [-14.8, 0.8] if oriented_mode else [-14.8, 14.8]
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(family="Inter, sans-serif", color="#0F172A"),
        title=dict(font=dict(family="Newsreader, Georgia, serif", size=15, color="#0F172A")),
        shapes=_fiba_court_shapes(oriented_half=oriented_mode),
        xaxis=dict(range=x_range, showgrid=False, zeroline=False, title="X (FIBA meters)", scaleanchor="y", scaleratio=1, color="#475569"),
        yaxis=dict(range=[-8.2, 8.2], showgrid=False, zeroline=False, title="Y (FIBA meters)", color="#475569"),
        height=560,
        margin=dict(l=30, r=20, t=55, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            x=0.0,
            y=-0.12,
            bgcolor="#FFFFFF",
            bordercolor="#E5E7EB",
            font=dict(color="#0F172A"),
            buttons=[
                dict(label="▶ Play (25 fps)", method="animate", args=[None, {"frame": {"duration": 40 * step_frames, "redraw": True}, "fromcurrent": True, "transition": {"duration": 0}}]),
                dict(label="⏸ Pause", method="animate", args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate", "transition": {"duration": 0}}]),
            ],
        )],
        sliders=[dict(
            active=0,
            y=-0.05,
            len=0.85,
            x=0.14,
            currentvalue=dict(prefix="Time: ", visible=True, font=dict(size=12, color="#0F172A")),
            bgcolor="#F1F5F9",
            activebgcolor="#EA580C",
            bordercolor="#E5E7EB",
            steps=[
                dict(
                    method="animate",
                    args=[[str(int(f))], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}],
                    label=(
                        f"{by_frame[int(f)]['shotClock'].iloc[0]:.1f}s"
                        if (idx_s % max(1, len(frames_anim) // 8) == 0 and pd.notna(by_frame[int(f)]["shotClock"].iloc[0]))
                        else (f"+{(int(f) - int(frames_anim[0])) / 25.0:.1f}s" if idx_s % max(1, len(frames_anim) // 8) == 0 else "")
                    ),
                )
                for idx_s, f in enumerate(frames_anim)
            ],
        )],
    )
    return fig


def render_tracking_player_2d(
    df_shots: pd.DataFrame,
    df_screens: pd.DataFrame,
    rosters: pd.DataFrame,
    matches: pd.DataFrame,
) -> None:
    """Render 25 fps Film Room UI."""
    st.markdown("#### 25 fps Sequence Film Room")
    st.caption(
        "Frame-by-frame player and ball tracking (25 Hz) with automatic on-ball / off-ball screen detections "
        "and spatial shot-quality annotations."
    )

    p_map = rosters.drop_duplicates("playerId").set_index("playerId")["playerName"].to_dict()
    match_labels = {
        int(m.id): f"{m.id} — {m.home_team['name']} vs {m.away_team['name']} ({m.home_score}-{m.away_score})"
        for m in matches.itertuples(index=False)
    }

    col1, col2, col3, col4 = st.columns([1.8, 1.1, 1.2, 1.0])
    with col1:
        sel_gid = st.selectbox("Game (10 tracked games)", list(match_labels.keys()), format_func=lambda k: match_labels[k], key="anim_gid")
    with col2:
        only_interesting = st.checkbox("Screen + shot only", value=True, key="anim_interesting")
    with col3:
        outlier_mode = st.selectbox(
            "ΔxP filter",
            ["All sequences", "High ΔxP (≥ +0.12)", "Low ΔxP (≤ −0.08)", "Extremes (|ΔxP| ≥ 0.12)"],
            key="anim_outlier_mode",
        )
    with col4:
        oriented_mode = st.checkbox("Offensive half-court", value=True, key="anim_half")

    chances = _load_chances()
    g_chances = chances[chances["gameId"] == sel_gid].copy()
    g_screens = df_screens[df_screens["gameId"] == sel_gid].copy()
    g_shots = df_shots[df_shots["gameId"] == sel_gid].copy()

    sc_counts = g_screens.groupby("chanceId").size().rename("n_screens")
    sh_agg = g_shots.groupby("chanceId").agg(
        n_shots=("id", "count"),
        max_dxp=("delta_xp", "max"),
        min_dxp=("delta_xp", "min"),
        abs_dxp=("delta_xp", lambda s: float(s.abs().max()) if s.notna().any() else np.nan),
    )
    g_chances = g_chances.merge(sc_counts, left_on="id", right_index=True, how="left").merge(sh_agg, left_on="id", right_index=True, how="left")
    g_chances["n_screens"] = g_chances["n_screens"].fillna(0).astype(int)
    g_chances["n_shots"] = g_chances["n_shots"].fillna(0).astype(int)

    if only_interesting:
        cand_ch = g_chances[(g_chances["n_screens"] > 0) & (g_chances["n_shots"] > 0)]
        if cand_ch.empty:
            cand_ch = g_chances[g_chances["n_screens"] > 0]
    else:
        cand_ch = g_chances

    if outlier_mode.startswith("High"):
        cand_ch = cand_ch[cand_ch["max_dxp"].fillna(-999) >= 0.12].sort_values("max_dxp", ascending=False)
    elif outlier_mode.startswith("Low"):
        cand_ch = cand_ch[cand_ch["min_dxp"].fillna(999) <= -0.08].sort_values("min_dxp", ascending=True)
    elif outlier_mode.startswith("Extremes"):
        cand_ch = cand_ch[cand_ch["abs_dxp"].fillna(0) >= 0.12].sort_values("abs_dxp", ascending=False)
    else:
        cand_ch = cand_ch.sort_values(["period", "startFrame"])

    t_map: dict[int, str] = {}
    for m in matches.itertuples(index=False):
        t_map[int(m.home_team["id"])] = str(m.home_team["name"])
        t_map[int(m.away_team["id"])] = str(m.away_team["name"])

    ch_options = cand_ch["id"].tolist()
    ch_labels = {
        r.id: (
            f"Q{r.period} {r.startGameClock:.1f}s | {t_map.get(int(r.offTeamId), r.offTeamId)} | "
            f"{r.n_screens} screen(s), {r.n_shots} shot(s)"
            + (f" | ΔxP={r.max_dxp:+.2f}" if pd.notna(getattr(r, "max_dxp", np.nan)) else "")
            + f" -> {r.outcome}"
        )
        for r in cand_ch.itertuples(index=False)
    }

    if not ch_options:
        st.warning("No sequences match this filter.")
        return

    c_sel1, c_sel2 = st.columns([2.5, 1.0])
    with c_sel1:
        sel_cid = st.selectbox("Sequence (Chance)", ch_options, format_func=lambda x: ch_labels[x], key="anim_cid")
    with c_sel2:
        step_frames = st.selectbox("Playback sampling", [1, 2], index=1, format_func=lambda s: "Native 25 fps (1/1)" if s == 1 else "Smooth 12.5 fps (1/2)", key="anim_step")

    ch_row = cand_ch[cand_ch["id"] == sel_cid].iloc[0]
    df_tr = _load_game_tracking(sel_gid)
    sf, ef = int(ch_row["startFrame"]), int(ch_row["endFrame"])
    tr_seq = df_tr[df_tr["chanceId"] == sel_cid].copy()
    if tr_seq.empty:
        tr_seq = df_tr[(df_tr["frameIdx"] >= sf) & (df_tr["frameIdx"] <= ef)].copy()

    if tr_seq.empty:
        st.warning("No active tracking frames found for this sequence.")
        return

    u_frames = np.sort(tr_seq["frameIdx"].unique())
    if len(u_frames) > 350:
        u_frames = u_frames[-350:]
        tr_seq = tr_seq[tr_seq["frameIdx"].isin(u_frames)]

    seq_screens = g_screens[g_screens["chanceId"] == sel_cid].copy()
    seq_shots = g_shots[g_shots["chanceId"] == sel_cid].copy()
    match_row = matches[matches["id"] == sel_gid].iloc[0]

    fig = _build_25fps_animation(
        tr_seq=tr_seq,
        seq_screens=seq_screens,
        seq_shots=seq_shots,
        p_map=p_map,
        off_team_id=int(ch_row["offTeamId"]),
        oriented_mode=oriented_mode,
        step_frames=step_frames,
        home_team_id=int(match_row["home_team"]["id"]),
        away_team_id=int(match_row["away_team"]["id"]),
        home_team_name=str(match_row["home_team"]["name"]),
        away_team_name=str(match_row["away_team"]["name"]),
        chance_home_score=int(ch_row["homeStartScore"]),
        chance_away_score=int(ch_row["awayStartScore"]),
    )
    st.plotly_chart(fig, width="stretch")

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        st.markdown("**Detected Screens (25 fps)**")
        if not seq_screens.empty:
            disp_sc = seq_screens.copy()
            disp_sc["Screener"] = disp_sc["screenerId"].map(p_map).fillna(disp_sc["screenerId"].astype(str))
            disp_sc["Beneficiary"] = disp_sc["beneficiaryId"].map(p_map).fillna(disp_sc["beneficiaryId"].astype(str))
            st.dataframe(
                disp_sc[["frame", "screen_family", "screen_subtype", "coverage", "Screener", "Beneficiary", "separation_created_m", "fiba_zone"]].round(2),
                width="stretch",
                height=180,
                hide_index=True,
            )
        else:
            st.info("No screen detected in this sequence.")
    with col_e2:
        st.markdown("**Shots & Spatial Shot Quality**")
        if not seq_shots.empty:
            disp_sh = seq_shots.copy()
            disp_sh["Shooter"] = disp_sh["shooterId"].map(p_map).fillna(disp_sh["shooterId"].astype(str))
            disp_sh["Result"] = disp_sh["outcome"].map(lambda v: "Made" if _shot_is_success(v) else "Miss")
            show_sh_cols = [c for c in ["startFrame", "Shooter", "Result", "shot_value", "dist_hoop_m", "closest_def_dist_m", "xp", "sc_xp", "delta_xp", "delay_category"] if c in disp_sh.columns]
            st.dataframe(disp_sh[show_sh_cols].round(3), width="stretch", height=180, hide_index=True)
        else:
            st.info("No shot in this sequence (e.g., turnover or foul).")
