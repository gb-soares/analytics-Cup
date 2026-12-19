"""Tab 2: 25fps Tracking Sequence Animator with Screen Overlays."""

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
    """Build exact FIBA court shapes in meters (origin at court center)."""
    shapes: list[dict] = []
    line_style = dict(color="#cbd5e1", width=2)

    # Outer boundary
    x_min = -HALF_LENGTH_M
    x_max = 0.5 if oriented_half else HALF_LENGTH_M
    shapes.append(dict(type="rect", x0=-HALF_LENGTH_M, y0=-HALF_WIDTH_M, x1=HALF_LENGTH_M if not oriented_half else 0.0, y1=HALF_WIDTH_M, line=line_style))

    # Half-court line & center circle
    shapes.append(dict(type="line", x0=0.0, y0=-HALF_WIDTH_M, x1=0.0, y1=HALF_WIDTH_M, line=line_style))
    shapes.append(dict(type="circle", x0=-1.8, y0=-1.8, x1=1.8, y1=1.8, line=line_style))

    sides = [-1.0] if oriented_half else [-1.0, 1.0]
    for sgn in sides:
        hx = sgn * abs(HOOP_X_M)
        # Backboard & Hoop
        bx = sgn * (HALF_LENGTH_M - 1.20)
        shapes.append(dict(type="line", x0=bx, y0=-0.90, x1=bx, y1=0.90, line=dict(color="#f8fafc", width=3)))
        shapes.append(dict(type="circle", x0=hx - 0.23, y0=-0.23, x1=hx + 0.23, y1=0.23, line=dict(color="#f97316", width=2.5)))

        # Paint (5.80m x 4.90m)
        px_in = sgn * abs(PAINT_X_MAX_M)
        px_base = sgn * HALF_LENGTH_M
        shapes.append(dict(
            type="rect",
            x0=min(px_base, px_in),
            y0=-PAINT_Y_HALF_M,
            x1=max(px_base, px_in),
            y1=PAINT_Y_HALF_M,
            fillcolor="rgba(56, 189, 248, 0.08)",
            line=line_style,
        ))
        # Free throw circle (r = 1.80 m)
        shapes.append(dict(type="circle", x0=px_in - 1.8, y0=-1.8, x1=px_in + 1.8, y1=1.8, line=line_style))

        # Restricted area arc
        theta_ra = np.linspace(-np.pi / 2, np.pi / 2, 30) if sgn < 0 else np.linspace(np.pi / 2, 3 * np.pi / 2, 30)
        ra_x = hx + RA_RADIUS_M * np.cos(theta_ra)
        ra_y = RA_RADIUS_M * np.sin(theta_ra)
        path_ra = "M " + " L ".join(f"{x:.3f},{y:.3f}" for x, y in zip(ra_x, ra_y))
        shapes.append(dict(type="path", path=path_ra, line=dict(color="#f59e0b", width=1.8)))

        # 3-point line (6.60m corners + 6.75m arc)
        break_x = sgn * abs(THREE_PT_ARC_BREAK_X_M)
        shapes.append(dict(type="line", x0=px_base, y0=THREE_PT_CORNER_Y_M, x1=break_x, y1=THREE_PT_CORNER_Y_M, line=line_style))
        shapes.append(dict(type="line", x0=px_base, y0=-THREE_PT_CORNER_Y_M, x1=break_x, y1=-THREE_PT_CORNER_Y_M, line=line_style))

        ang_max = np.arcsin(THREE_PT_CORNER_Y_M / THREE_PT_RADIUS_M)
        if sgn < 0:
            thetas = np.linspace(-ang_max, ang_max, 60)
        else:
            thetas = np.linspace(np.pi - ang_max, np.pi + ang_max, 60)
        arc_x = hx + THREE_PT_RADIUS_M * np.cos(thetas)
        arc_y = THREE_PT_RADIUS_M * np.sin(thetas)
        path_3 = "M " + " L ".join(f"{x:.3f},{y:.3f}" for x, y in zip(arc_x, arc_y))
        shapes.append(dict(type="path", path=path_3, line=line_style))

    return shapes


@st.cache_data(show_spinner=False)
@st.cache_resource(show_spinner=False)
def _load_chances() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "micro" / "chances.parquet")


def _load_game_tracking(game_id: int) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "tracking" / f"{game_id}.parquet")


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
    home_team_name: str = "Dom.",
    away_team_name: str = "Ext.",
    chance_home_score: int = 0,
    chance_away_score: int = 0,
) -> go.Figure:
    """Create Plotly 25fps interactive animation of players, ball, trails, and detected screens."""
    x_col = "x_off_m" if oriented_mode else "x_m"
    y_col = "y_off_m" if oriented_mode else "y_m"

    frames_all = np.sort(tr_seq["frameIdx"].unique())
    frames_anim = frames_all[::step_frames]

    # Group tracking by frameIdx for fast lookup
    by_frame = {int(f): grp for f, grp in tr_seq.groupby("frameIdx", sort=False)}
    trail_len = 20  # 0.8s trail

    def _shot_is_success(row: pd.Series) -> bool:
        outcome = row.get("outcome")
        if pd.isna(outcome):
            return False
        if isinstance(outcome, (bool, np.bool_)):
            return bool(outcome)
        if isinstance(outcome, (int, float, np.integer, np.floating)):
            return float(outcome) > 0
        return str(outcome).strip().lower() in {"1", "true", "made", "yes", "fgm", "réussi", "success"}

    def _score_at_frame(f_idx: int) -> tuple[int, int]:
        home_score = int(chance_home_score)
        away_score = int(chance_away_score)
        if seq_shots.empty:
            return home_score, away_score

        for _, shot in seq_shots.sort_values("startFrame").iterrows():
            shot_frame = pd.to_numeric(pd.Series([shot.get("startFrame")]), errors="coerce").iloc[0]
            if pd.isna(shot_frame) or float(shot_frame) > f_idx or not _shot_is_success(shot):
                continue
            points = int(pd.to_numeric(pd.Series([shot.get("points_scored", shot.get("shot_value", 0))]), errors="coerce").fillna(0).iloc[0])
            shot_team = int(shot["offTeamId"]) if pd.notna(shot.get("offTeamId")) else off_team_id
            if shot_team == home_team_id:
                home_score += points
            elif shot_team == away_team_id:
                away_score += points
        return home_score, away_score

    def _score_label(f_idx: int) -> str:
        home_score, away_score = _score_at_frame(f_idx)
        return f"SCORE {home_team_name} {home_score} — {away_team_name} {away_score}"

    plotly_frames: list[go.Frame] = []

    def _frame_traces(f_idx: int) -> list[go.Scatter]:
        grp = by_frame[f_idx]
        off_p = grp[(grp["entity_type"] != "ball") & (grp["teamId"] == off_team_id)].sort_values("playerId")
        def_p = grp[(grp["entity_type"] != "ball") & (grp["teamId"] != off_team_id)].sort_values("playerId")
        ball = grp[grp["entity_type"] == "ball"]

        # Recent trails for offensive players & ball
        f_trail = tr_seq[(tr_seq["frameIdx"] >= f_idx - trail_len) & (tr_seq["frameIdx"] <= f_idx)]
        b_trail = f_trail[f_trail["entity_type"] == "ball"].sort_values("frameIdx")

        # Active screens within +/- 15 frames (+/- 0.6s) of current frame
        act_sc = seq_screens[
            (seq_screens["frame"] >= f_idx - 15) & (seq_screens["frame"] <= f_idx + 15)
        ] if not seq_screens.empty else pd.DataFrame()

        sc_x, sc_y, sc_text = [], [], []
        link_x, link_y = [], []
        if not act_sc.empty:
            p_lookup = grp[grp["entity_type"] != "ball"].set_index("playerId")
            for _, sr in act_sc.iterrows():
                sid = int(sr["screenerId"])
                bid = int(sr["beneficiaryId"])
                if sid in p_lookup.index and bid in p_lookup.index:
                    sx_p, sy_p = float(p_lookup.loc[sid, x_col]), float(p_lookup.loc[sid, y_col])
                    bx_p, by_p = float(p_lookup.loc[bid, x_col]), float(p_lookup.loc[bid, y_col])
                    sc_x.extend([sx_p, bx_p])
                    sc_y.extend([sy_p, by_p])
                    tag = f"{sr['screen_subtype']} ({sr['coverage']})"
                    sc_text.extend([f"POSEUR: {tag}", f"BÉNÉF: {p_map.get(bid, str(bid))}"])
                    link_x.extend([sx_p, bx_p, None])
                    link_y.extend([sy_p, by_p, None])

        # Active shot marker near shot frame
        act_sh = seq_shots[(seq_shots["startFrame"] >= f_idx - 12) & (seq_shots["startFrame"] <= f_idx + 12)] if not seq_shots.empty else pd.DataFrame()
        sh_x: list[float] = []
        sh_y: list[float] = []
        sh_txt: list[str] = []
        sh_colors: list[str] = []
        sh_symbols: list[str] = []
        if not act_sh.empty:
            for _, r in act_sh.iterrows():
                shot_x = float(r["loc_x_m"])
                if oriented_mode:
                    shot_x *= 1.0 if bool(r.get("leftHoop", True)) else -1.0
                sh_x.append(shot_x)
                sh_y.append(float(r["loc_y_m"]))

                success = _shot_is_success(r)
                shot_score_h, shot_score_a = _score_at_frame(int(r["startFrame"]))
                xp_txt = f"xP={float(r['xp']):.2f}" if pd.notna(r.get("xp")) else "xP=—"
                dxp_txt = f"ΔxP={float(r['delta_xp']):+.2f}" if pd.notna(r.get("delta_xp")) else "ΔxP=—"
                result_txt = "✓ RÉUSSI" if success else "✕ MANQUÉ"
                sh_txt.append(f"{result_txt} | {xp_txt} | {dxp_txt}<br>Score {shot_score_h}-{shot_score_a}")
                sh_colors.append("#22c55e" if success else "#ef4444")
                sh_symbols.append("circle" if success else "x")

        off_hover = [
            f"{p_map.get(int(r['playerId']), str(r['playerId']))} (#{r['jersey']})<br>Vitesse: {r['speed_mps']:.2f} m/s"
            for _, r in off_p.iterrows()
        ]
        def_hover = [
            f"{p_map.get(int(r['playerId']), str(r['playerId']))} (#{r['jersey']})<br>Vitesse: {r['speed_mps']:.2f} m/s"
            for _, r in def_p.iterrows()
        ]

        ball_size = float(np.clip(10 + 3.5 * ball["z_m"].iloc[0], 9, 24)) if not ball.empty else 12

        return [
            # 0: Ball trail
            go.Scatter(
                x=b_trail[x_col], y=b_trail[y_col],
                mode="lines", line=dict(color="rgba(249, 115, 22, 0.45)", width=2),
                name="Trajectoire ballon", hoverinfo="skip",
            ),
            # 1: Screen link line
            go.Scatter(
                x=link_x, y=link_y,
                mode="lines", line=dict(color="#facc15", width=3.5, dash="dot"),
                name="Lien écran actif", hoverinfo="skip",
            ),
            # 2: Screen halos
            go.Scatter(
                x=sc_x, y=sc_y,
                mode="markers+text",
                marker=dict(size=28, color="rgba(250, 204, 21, 0.22)", line=dict(color="#facc15", width=2.5)),
                text=sc_text, textposition="top center", textfont=dict(color="#fde047", size=11),
                name="Écran détecté (25fps)",
            ),
            # 3: Offense players
            go.Scatter(
                x=off_p[x_col], y=off_p[y_col],
                mode="markers+text",
                marker=dict(size=18, color="#38bdf8", line=dict(color="#ffffff", width=1.5)),
                text=off_p["jersey"], textposition="middle center", textfont=dict(color="#0f172a", size=10, family="Arial Black"),
                hovertext=off_hover, hoverinfo="text",
                name="Attaque",
            ),
            # 4: Defense players
            go.Scatter(
                x=def_p[x_col], y=def_p[y_col],
                mode="markers+text",
                marker=dict(size=18, color="#f43f5e", line=dict(color="#ffffff", width=1.5)),
                text=def_p["jersey"], textposition="middle center", textfont=dict(color="#ffffff", size=10, family="Arial Black"),
                hovertext=def_hover, hoverinfo="text",
                name="Défense",
            ),
            # 5: Ball
            go.Scatter(
                x=ball[x_col], y=ball[y_col],
                mode="markers",
                marker=dict(size=ball_size, color="#f97316", line=dict(color="#ffffff", width=1.5)),
                name="Ballon",
                hovertext=[f"Ballon z={ball['z_m'].iloc[0]:.2f} m"] if not ball.empty else [],
                hoverinfo="text",
            ),
            # 6: Shot highlight
            go.Scatter(
                x=sh_x, y=sh_y,
                mode="markers+text",
                marker=dict(size=24, symbol=sh_symbols, color=sh_colors, line=dict(color="#ffffff", width=1.5)),
                text=sh_txt, textposition="bottom center", textfont=dict(size=11),
                name="Tir (vert = réussi, rouge = manqué)",
            ),
        ]

    init_traces = _frame_traces(int(frames_anim[0]))
    for f_idx in frames_anim:
        grp_f = by_frame[int(f_idx)]
        gc = float(grp_f["gameClock"].iloc[0])
        sc = grp_f["shotClock"].iloc[0]
        sc_str = f"{sc:.1f}s" if pd.notna(sc) else "—"
        plotly_frames.append(
            go.Frame(
                data=_frame_traces(int(f_idx)),
                name=str(int(f_idx)),
                layout=go.Layout(title_text=f"Frame {int(f_idx)} | {_score_label(int(f_idx))} | GameClock: {gc:.1f}s | ShotClock: {sc_str}"),
            )
        )

    fig = go.Figure(data=init_traces, frames=plotly_frames)
    x_range = [-14.8, 0.8] if oriented_mode else [-14.8, 14.8]
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
        shapes=_fiba_court_shapes(oriented_half=oriented_mode),
        xaxis=dict(range=x_range, showgrid=False, zeroline=False, title="X (mètres FIBA)", scaleanchor="y", scaleratio=1),
        yaxis=dict(range=[-8.2, 8.2], showgrid=False, zeroline=False, title="Y (mètres FIBA)"),
        height=580,
        margin=dict(l=30, r=20, t=55, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.0,
                y=-0.12,
                buttons=[
                    dict(
                        label="▶ Play (25 fps)",
                        method="animate",
                        args=[None, {"frame": {"duration": 40 * step_frames, "redraw": True}, "fromcurrent": True, "transition": {"duration": 0}}],
                    ),
                    dict(
                        label="⏸ Pause",
                        method="animate",
                        args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate", "transition": {"duration": 0}}],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                y=-0.05,
                len=0.85,
                x=0.14,
                currentvalue=dict(prefix="Temps : ", visible=True, font=dict(size=12, color="#e2e8f0")),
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
            )
        ],
    )
    return fig


def render_tracking_player_2d(
    df_shots: pd.DataFrame,
    df_screens: pd.DataFrame,
    rosters: pd.DataFrame,
    matches: pd.DataFrame,
) -> None:
    """Render Tab 2 UI."""
    st.subheader("Visualiseur de séquences à 25 fps (Audit visuel & analyse tactique)")
    st.caption(
        "Lecteur 2D haute fréquence (25 images/seconde) superposant les 10 joueurs, le ballon (taille ∝ hauteur z), "
        "et les détections automatiques d'écrans porteurs (on-ball) et non-porteurs (off-ball)."
    )
    with st.expander("Comment interpréter cette vue ?", expanded=False):
        st.markdown(
            "- **Rôle tactique** : validation vidéo 25 fps des mécanismes géométriques derrière un `ΔxP` élevé ou faible.\n"
            "- **Points à observer** : angle du poseur d'écran (halo jaune), timing de la passe ou du *drive*, "
            "réaction du défenseur (Drop, Switch, Blitz, Hedge) et *spacing* des 3 autres attaquants.\n"
            "- **Filtre outliers ΔxP** : isolez rapidement les séquences les plus créatrices (hauts `ΔxP`) ou les pires lectures (bas `ΔxP`)."
        )

    focused = st.session_state.get("focused_possession")
    if focused:
        dxp_txt = f"{focused['delta_xp']:+.3f}" if focused.get("delta_xp") is not None else "—"
        st.info(
            f"🎬 **Séquence ciblée depuis Synthèse** : {focused['off_team_name']} vs {focused['def_team_name']} "
            f"(Q{focused['period']} {focused['startGameClock']:.1f}s) — Tireur : **{focused['shooter_name']}** | "
            f"`ΔxP = {dxp_txt}` (`chanceId={focused['chanceId']}`)"
        )

    p_map = rosters.drop_duplicates("playerId").set_index("playerId")["playerName"].to_dict()

    # Match selector
    match_labels = {
        int(m["id"]): f"{m['id']} — {m['home_team']['name']} vs {m['away_team']['name']} ({m['home_score']}-{m['away_score']})"
        for _, m in matches.iterrows()
    }
    col1, col2, col3, col4 = st.columns([1.8, 1.2, 1.2, 1.0])
    with col1:
        sel_gid = st.selectbox("Match (10 matchs 25 fps)", list(match_labels.keys()), format_func=lambda k: match_labels[k], key="anim_gid")
    with col2:
        only_interesting = st.checkbox("Écran + tir uniquement", value=True, key="anim_interesting")
    with col3:
        outlier_mode = st.selectbox(
            "Filtre ΔxP (outliers)",
            [
                "Toutes les séquences",
                "Outliers hauts (Top ΔxP ≥ +0.12)",
                "Outliers bas (Pires ΔxP ≤ -0.08)",
                "Extrêmes combinés (|ΔxP| ≥ 0.12)",
            ],
            key="anim_outlier_mode",
        )
    with col4:
        oriented_mode = st.checkbox("Demi-terrain offensif", value=True, key="anim_half")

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

    if outlier_mode.startswith("Outliers hauts"):
        cand_ch = cand_ch[cand_ch["max_dxp"].fillna(-999) >= 0.12].sort_values("max_dxp", ascending=False)
    elif outlier_mode.startswith("Outliers bas"):
        cand_ch = cand_ch[cand_ch["min_dxp"].fillna(999) <= -0.08].sort_values("min_dxp", ascending=True)
    elif outlier_mode.startswith("Extrêmes"):
        cand_ch = cand_ch[cand_ch["abs_dxp"].fillna(0) >= 0.12].sort_values("abs_dxp", ascending=False)
    else:
        cand_ch = cand_ch.sort_values(["period", "startFrame"])

    t_map = {}
    for _, m in matches.iterrows():
        t_map[int(m["home_team"]["id"])] = m["home_team"]["name"]
        t_map[int(m["away_team"]["id"])] = m["away_team"]["name"]

    ch_options = cand_ch["id"].tolist()
    ch_labels = {
        r["id"]: (
            f"Q{r['period']} {r['startGameClock']:.1f}s | {t_map.get(int(r['offTeamId']), r['offTeamId'])} | "
            f"{r['n_screens']} écran(s), {r['n_shots']} tir(s)"
            + (f" | ΔxP={r['max_dxp']:+.2f}" if pd.notna(r.get("max_dxp")) else "")
            + f" -> {r['outcome']}"
        )
        for _, r in cand_ch.iterrows()
    }

    if not ch_options:
        st.warning("Aucune séquence disponible pour ce filtre.")
        return

    c_sel1, c_sel2 = st.columns([2.5, 1.0])
    with c_sel1:
        sel_cid = st.selectbox("Séquence (Chance)", ch_options, format_func=lambda x: ch_labels[x], key="anim_cid")
    with c_sel2:
        step_frames = st.selectbox("Sous-échantillonnage lecture", [1, 2], format_func=lambda s: "25 fps natif (1/1)" if s == 1 else "12.5 fps fluide (1/2)", key="anim_step")

    ch_row = cand_ch[cand_ch["id"] == sel_cid].iloc[0]
    df_tr = _load_game_tracking(sel_gid)
    # Include a small 0.5s buffer around the chance if available
    sf, ef = int(ch_row["startFrame"]), int(ch_row["endFrame"])
    tr_seq = df_tr[df_tr["chanceId"] == sel_cid].copy()
    if tr_seq.empty:
        tr_seq = df_tr[(df_tr["frameIdx"] >= sf) & (df_tr["frameIdx"] <= ef)].copy()

    if tr_seq.empty:
        st.warning("Pas de données de tracking actives sur cette séquence.")
        return

    # Cap sequence length to 350 frames (~14s) for snappy browser animation
    u_frames = np.sort(tr_seq["frameIdx"].unique())
    if len(u_frames) > 350:
        u_frames = u_frames[-350:]
        tr_seq = tr_seq[tr_seq["frameIdx"].isin(u_frames)]

    seq_screens = g_screens[g_screens["chanceId"] == sel_cid].copy()
    seq_shots = g_shots[g_shots["chanceId"] == sel_cid].copy()

    match_row = matches[matches["id"] == sel_gid].iloc[0]
    home_team_id = int(match_row["home_team"]["id"])
    away_team_id = int(match_row["away_team"]["id"])

    fig = _build_25fps_animation(
        tr_seq=tr_seq,
        seq_screens=seq_screens,
        seq_shots=seq_shots,
        p_map=p_map,
        off_team_id=int(ch_row["offTeamId"]),
        oriented_mode=oriented_mode,
        step_frames=step_frames,
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        home_team_name=str(match_row["home_team"]["name"]),
        away_team_name=str(match_row["away_team"]["name"]),
        chance_home_score=int(ch_row["homeStartScore"]),
        chance_away_score=int(ch_row["awayStartScore"]),
    )
    st.plotly_chart(fig, width="stretch")

    # Event details tables under the court
    col_e1, col_e2 = st.columns(2)
    with col_e1:
        st.markdown("#### Écrans détectés (25 fps) dans la séquence")
        if not seq_screens.empty:
            disp_sc = seq_screens.copy()
            disp_sc["Poseur"] = disp_sc["screenerId"].map(p_map).fillna(disp_sc["screenerId"].astype(str))
            disp_sc["Bénéficiaire"] = disp_sc["beneficiaryId"].map(p_map).fillna(disp_sc["beneficiaryId"].astype(str))
            st.dataframe(
                disp_sc[["frame", "screen_family", "screen_subtype", "coverage", "Poseur", "Bénéficiaire", "separation_created_m", "fiba_zone"]].round(2),
                width="stretch",
                height=180,
            )
        else:
            st.info("Aucun écran détecté sur cette séquence.")
    with col_e2:
        st.markdown("#### Tirs et qualité situationnelle (`xP` / `ΔxP`)")
        if not seq_shots.empty:
            disp_sh = seq_shots.copy()
            disp_sh["Tireur"] = disp_sh["shooterId"].map(p_map).fillna(disp_sh["shooterId"].astype(str))
            disp_sh["Résultat"] = disp_sh["outcome"].apply(
                lambda v: "✓ Réussi" if (bool(v) if isinstance(v, (bool, np.bool_)) else str(v).strip().lower() in {"1", "true", "fgm", "made", "réussi"}) else "✕ Manqué"
            )
            st.dataframe(
                disp_sh[["startFrame", "Tireur", "Résultat", "shot_value", "dist_hoop_m", "closest_def_dist_m", "xp", "delta_xp", "delta_xp_screen_creation", "delta_xp_offensive_read"]].round(3),
                width="stretch",
                height=180,
            )
        else:
            st.info("Aucun tir dans cette séquence (ex. turnover ou faute).")