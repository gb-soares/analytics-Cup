"""Module 2: Automatic 25fps Geometric & Kinematic Screen Detector.

Detects from normalized 25fps FIBA-meter tracking data:
- On-ball screens: Pick & Roll, Pick & Pop, DHO (Dribble Hand-Off)
- Off-ball screens: Pin-down, Flare, Back-screen, Cross/Off-ball

Extracts for each detected screen:
- Actors: screenerId, beneficiaryId, screenerDefId, beneficiaryDefId
- Spatial context: x_m, y_m, fiba_zone, locationType (middle / wing / stepUp / interior)
- Separation created: def_dist_before_m, def_dist_after_m, separation_created_m
- Defensive coverage classification: Switch, Blitz, Hedge/Show, Drop/Soft, Under, Over
- Cross-validation metrics against SkillCorner Dynamic Events (picks, off_ball_screens, handoffs)
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter

from src.config import (
    DT,
    FPS,
    HOOP_X_M,
    HOOP_Y_M,
    PROCESSED_DIR,
    THREE_PT_RADIUS_M,
    classify_fiba_zone,
    is_three_pointer_fiba,
)


def _smooth_positions(pos: np.ndarray, window: int = 5) -> np.ndarray:
    """Apply Savitzky-Golay smoothing along time axis (axis=0) if sequence is long enough."""
    if pos.shape[0] < window:
        return pos.copy()
    return savgol_filter(pos, window_length=window, polyorder=2, axis=0, mode="interp")


def _compute_velocities(pos: np.ndarray) -> np.ndarray:
    """Compute velocity vectors (m/s) using central differences over +/- 2 frames (0.16s)."""
    T = pos.shape[0]
    if T < 5:
        return np.zeros_like(pos)
    vel = np.zeros_like(pos)
    vel[2:-2] = (pos[4:] - pos[:-4]) / (4.0 * DT)
    vel[:2] = vel[2:3]
    vel[-2:] = vel[-3:-2]
    return vel


def _classify_location_type(x_m: float, y_m: float) -> str:
    """Classify tactical screen location: middle, wing, stepUp, or interior/corner."""
    dist_hoop = float(np.hypot(x_m - HOOP_X_M, y_m - HOOP_Y_M))
    angle_deg = abs(float(np.degrees(np.arctan2(y_m - HOOP_Y_M, x_m - HOOP_X_M))))
    if dist_hoop < 4.5:
        return "interior"
    if angle_deg <= 25.0:
        return "middle"
    if angle_deg <= 60.0:
        return "wing"
    return "stepUp"


def _classify_coverage(
    s_pos: np.ndarray,
    b_pos: np.ndarray,
    ds_pos: np.ndarray,
    db_pos: np.ndarray,
    t_idx: int,
) -> str:
    """Classify defensive screen coverage purely from 25fps player kinematics around t_idx.

    Classes: 'Switch', 'Blitz', 'Hedge/Show', 'Drop/Soft', 'Under', 'Over'
    """
    T = s_pos.shape[0]
    pre_idx = max(0, t_idx - 10)
    post_idx = min(T - 1, t_idx + 20)  # +0.8s after screen peak
    w_start = max(0, t_idx - 5)
    w_end = min(T, t_idx + 18)

    # Distances at post_idx (+0.8s)
    d_db_b_post = float(np.hypot(*(db_pos[post_idx] - b_pos[post_idx])))
    d_ds_b_post = float(np.hypot(*(ds_pos[post_idx] - b_pos[post_idx])))
    d_db_s_post = float(np.hypot(*(db_pos[post_idx] - s_pos[post_idx])))
    d_ds_s_post = float(np.hypot(*(ds_pos[post_idx] - s_pos[post_idx])))

    # 1. Switch: screener defender stays on beneficiary & beneficiary defender stays on screener
    if (d_ds_b_post + 0.45 < d_db_b_post) and (d_db_s_post < d_ds_s_post + 0.3):
        return "Switch"

    # Window distances during action [t-0.16s, t+0.72s]
    d_ds_b_win = np.hypot(ds_pos[w_start:w_end, 0] - b_pos[w_start:w_end, 0],
                          ds_pos[w_start:w_end, 1] - b_pos[w_start:w_end, 1])
    d_db_b_win = np.hypot(db_pos[w_start:w_end, 0] - b_pos[w_start:w_end, 0],
                          db_pos[w_start:w_end, 1] - b_pos[w_start:w_end, 1])
    min_ds_b = float(np.min(d_ds_b_win))
    # Sustained double-team: both defenders simultaneously <= 1.85m for at least 8 frames (0.32s)
    both_tight_frames = int(np.sum(np.maximum(d_ds_b_win, d_db_b_win) <= 1.85))

    hoop = np.array([HOOP_X_M, HOOP_Y_M])
    ds_hoop_pre = float(np.hypot(*(ds_pos[pre_idx] - hoop)))
    ds_hoop_peak = float(np.hypot(*(ds_pos[t_idx] - hoop)))
    ds_hoop_post = float(np.hypot(*(ds_pos[post_idx] - hoop)))
    s_hoop_peak = float(np.hypot(*(s_pos[t_idx] - hoop)))

    # 2. Blitz / Trap: sustained double-team where ds steps up to trap (not dropping)
    if both_tight_frames >= 8 and ds_hoop_peak >= s_hoop_peak - 0.8:
        return "Blitz"

    # 3. Drop / Soft: screener's defender stays clearly closer to hoop than screener (cushion >= 1.25m) or drops back
    if (s_hoop_peak - ds_hoop_peak >= 1.25) or (ds_hoop_post - ds_hoop_pre <= -0.55 and min_ds_b > 2.2):
        return "Drop/Soft"

    # 4. Hedge / Show: screener's defender steps up at/above screen level and approaches beneficiary (<= 2.6m)
    if min_ds_b <= 2.60 and (ds_hoop_peak >= s_hoop_peak - 1.0):
        return "Hedge/Show"

    # 5. Under vs Over: check whether beneficiary defender goes on hoop-side (Under) or ball-side (Over) of screener
    # Evaluate around closest approach between db and s within [t-8, t+10]
    cw_start = max(0, t_idx - 8)
    cw_end = min(T, t_idx + 11)
    d_db_s_win = np.hypot(db_pos[cw_start:cw_end, 0] - s_pos[cw_start:cw_end, 0],
                          db_pos[cw_start:cw_end, 1] - s_pos[cw_start:cw_end, 1])
    c_rel = int(np.argmin(d_db_s_win)) + cw_start
    db_hoop_cross = float(np.hypot(*(db_pos[c_rel] - hoop)))
    s_hoop_cross = float(np.hypot(*(s_pos[c_rel] - hoop)))
    if db_hoop_cross + 0.15 < s_hoop_cross:
        return "Under"
    return "Over"


def _classify_subtype(
    family: str,
    s_pos: np.ndarray,
    b_pos: np.ndarray,
    t_idx: int,
    is_dho: bool,
) -> str:
    """Classify screen subtype within on_ball / off_ball."""
    T = s_pos.shape[0]
    pre_idx = max(0, t_idx - 12)
    post_idx = min(T - 1, t_idx + 30)  # +1.2s
    hoop = np.array([HOOP_X_M, HOOP_Y_M])

    if family == "on_ball":
        if is_dho:
            return "DHO"
        s_hoop_at = float(np.hypot(*(s_pos[t_idx] - hoop)))
        s_hoop_post = float(np.hypot(*(s_pos[post_idx] - hoop)))
        s_outside_post = bool(is_three_pointer_fiba(float(s_pos[post_idx, 0]), float(s_pos[post_idx, 1])))
        if (s_hoop_post - s_hoop_at >= 0.7) or s_outside_post:
            return "Pick & Pop"
        return "Pick & Roll"

    # Off-ball subtypes
    b_hoop_pre = float(np.hypot(*(b_pos[pre_idx] - hoop)))
    b_hoop_post = float(np.hypot(*(b_pos[post_idx] - hoop)))
    dx = float(b_pos[post_idx, 0] - b_pos[pre_idx, 0])
    dy = float(b_pos[post_idx, 1] - b_pos[pre_idx, 1])
    delta_hoop = b_hoop_post - b_hoop_pre

    if delta_hoop <= -1.0:
        return "Back-screen"
    if delta_hoop >= 0.9:
        if abs(dy) > abs(dx) * 1.15:
            return "Flare"
        return "Pin-down"
    if abs(dy) > abs(dx) * 1.3:
        return "Flare"
    return "Off-ball (cross)"


def detect_screens_in_game(
    game_id: int,
    df_tr: pd.DataFrame | None = None,
    df_chances: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Detect all on-ball and off-ball screens in one game from 25fps tracking data."""
    if df_tr is None:
        df_tr = pd.read_parquet(PROCESSED_DIR / "tracking" / f"{game_id}.parquet")
    if df_chances is None:
        ch_all = pd.read_parquet(PROCESSED_DIR / "micro" / "chances.parquet")
        df_chances = ch_all[ch_all["gameId"] == game_id]

    # Filter tracking frames that belong to a frontcourt chance and have valid offTeamId
    tr_ch = df_tr[df_tr["chanceId"].notna() & (df_tr["offTeamId"] > 0)].copy()
    if tr_ch.empty:
        return pd.DataFrame()

    tr_ch["is_off"] = tr_ch["teamId"] == tr_ch["offTeamId"]
    chance_meta = df_chances.set_index("id")[["possessionId", "period", "defTeamId", "offTeamId"]].to_dict("index")

    events: list[dict[str, Any]] = []
    hoop = np.array([HOOP_X_M, HOOP_Y_M], dtype=float)

    for cid, grp in tr_ch.groupby("chanceId", sort=False):
        meta = chance_meta.get(cid)
        if meta is None:
            continue
        frames = np.sort(grp["frameIdx"].unique())
        T = len(frames)
        if T < 18:
            continue

        # Identify consistent 5-on-5 players (take most frequent 5 off & 5 def in chance)
        off_df = grp[(grp["entity_type"] != "ball") & grp["is_off"]]
        def_df = grp[(grp["entity_type"] != "ball") & (~grp["is_off"])]
        ball_df = grp[grp["entity_type"] == "ball"]

        off_pids = off_df["playerId"].value_counts().head(5).index.to_numpy(dtype=int)
        def_pids = def_df["playerId"].value_counts().head(5).index.to_numpy(dtype=int)
        if len(off_pids) < 5 or len(def_pids) < 5:
            continue

        frame_to_i = {int(f): i for i, f in enumerate(frames)}
        off_pid_to_j = {int(p): j for j, p in enumerate(off_pids)}
        def_pid_to_k = {int(p): k for k, p in enumerate(def_pids)}

        off_pos = np.full((T, 5, 2), np.nan, dtype=float)
        def_pos = np.full((T, 5, 2), np.nan, dtype=float)
        ball_pos = np.full((T, 3), np.nan, dtype=float)
        shot_clocks = np.full(T, np.nan, dtype=float)
        game_clocks = np.full(T, np.nan, dtype=float)

        # Fast vectorized fill
        fi_off = off_df["frameIdx"].map(frame_to_i).to_numpy()
        pj_off = off_df["playerId"].map(off_pid_to_j)
        valid_o = pj_off.notna().to_numpy()
        off_pos[fi_off[valid_o], pj_off[valid_o].to_numpy(dtype=int), 0] = off_df.loc[valid_o, "x_off_m"].to_numpy()
        off_pos[fi_off[valid_o], pj_off[valid_o].to_numpy(dtype=int), 1] = off_df.loc[valid_o, "y_off_m"].to_numpy()

        fi_def = def_df["frameIdx"].map(frame_to_i).to_numpy()
        pk_def = def_df["playerId"].map(def_pid_to_k)
        valid_d = pk_def.notna().to_numpy()
        def_pos[fi_def[valid_d], pk_def[valid_d].to_numpy(dtype=int), 0] = def_df.loc[valid_d, "x_off_m"].to_numpy()
        def_pos[fi_def[valid_d], pk_def[valid_d].to_numpy(dtype=int), 1] = def_df.loc[valid_d, "y_off_m"].to_numpy()

        fi_b = ball_df["frameIdx"].map(frame_to_i).to_numpy()
        ball_pos[fi_b, 0] = ball_df["x_off_m"].to_numpy()
        ball_pos[fi_b, 1] = ball_df["y_off_m"].to_numpy()
        ball_pos[fi_b, 2] = ball_df["z_m"].to_numpy()
        shot_clocks[fi_b] = ball_df["shotClock"].to_numpy()
        game_clocks[fi_b] = ball_df["gameClock"].to_numpy()

        if np.isnan(off_pos).any() or np.isnan(def_pos).any() or np.isnan(ball_pos[:, :2]).any():
            # Forward/backward fill brief missing frames
            for arr in (off_pos.reshape(T, -1), def_pos.reshape(T, -1), ball_pos):
                df_tmp = pd.DataFrame(arr).ffill().bfill()
                arr[:] = df_tmp.to_numpy()
            if np.isnan(off_pos).any() or np.isnan(def_pos).any():
                continue

        # Smooth trajectories (5-frame Savitzky-Golay)
        off_sm = _smooth_positions(off_pos, window=5)
        def_sm = _smooth_positions(def_pos, window=5)
        ball_sm = _smooth_positions(ball_pos[:, :2], window=5)

        off_vel = _compute_velocities(off_sm)
        off_spd = np.hypot(off_vel[:, :, 0], off_vel[:, :, 1])

        # Identify ball carrier index (0..4) or -1 at each frame
        d_ball_off = np.hypot(off_sm[:, :, 0] - ball_sm[:, None, 0], off_sm[:, :, 1] - ball_sm[:, None, 1])
        min_db_idx = np.argmin(d_ball_off, axis=1)
        min_db_val = d_ball_off[np.arange(T), min_db_idx]
        carrier_idx = np.where((min_db_val <= 1.45) & (ball_pos[:, 2] <= 2.5), min_db_idx, -1)

        # Precompute 5x5 offensive-offensive & offensive-defensive distance matrices
        diff_oo = off_sm[:, :, None, :] - off_sm[:, None, :, :]  # (T, s, b, 2)
        dist_oo = np.hypot(diff_oo[:, :, :, 0], diff_oo[:, :, :, 1])

        diff_od = off_sm[:, :, None, :] - def_sm[:, None, :, :]  # (T, p, d, 2)
        dist_od = np.hypot(diff_od[:, :, :, 0], diff_od[:, :, :, 1])

        # Compute 1-to-1 defender matchup every 5 frames via Hungarian assignment
        matchup_def = np.zeros((T, 5), dtype=int)
        for t in range(0, T, 5):
            _, col_ind = linear_sum_assignment(dist_od[t])
            end_t = min(T, t + 5)
            matchup_def[t:end_t] = col_ind

        # Evaluate each pair (screener s, beneficiary b)
        for s in range(5):
            for b in range(5):
                if s == b:
                    continue
                # Frontcourt + proximity + screener speed condition
                in_frontcourt = off_sm[:, s, 0] < -0.5
                close_sb = dist_oo[:, s, b] <= 2.65
                s_anchored = off_spd[:, s] <= 2.65

                # Defender of beneficiary (taken from pre-window -10 frames or current matchup)
                pre_t_arr = np.maximum(0, np.arange(T) - 10)
                db_arr = matchup_def[pre_t_arr, b]
                d_s_db = dist_od[np.arange(T), s, db_arr]
                close_s_db = d_s_db <= 2.15

                cand_mask = in_frontcourt & close_sb & s_anchored & close_s_db
                if not np.any(cand_mask):
                    continue

                # Cluster contiguous candidate frames (merge gaps <= 25 frames = 1.0s)
                cand_idx = np.where(cand_mask)[0]
                splits = np.where(np.diff(cand_idx) > 25)[0] + 1
                clusters = np.split(cand_idx, splits)

                for cl in clusters:
                    if len(cl) < 4:
                        continue
                    # Peak interaction frame: minimize combined screener-beneficiary & screener-defender distance
                    score = 0.45 * dist_oo[cl, s, b] + 0.55 * d_s_db[cl]
                    t_peak = int(cl[int(np.argmin(score))])

                    # Require beneficiary movement / crossing through screen over [t_peak-10, t_peak+15]
                    t0 = max(0, t_peak - 10)
                    t1 = min(T - 1, t_peak + 15)
                    b_disp = float(np.hypot(*(off_sm[t1, b] - off_sm[t0, b])))
                    if b_disp < 1.35:
                        continue

                    # Check if screen is on-ball or off-ball
                    win_c = carrier_idx[max(0, t_peak - 10):min(T, t_peak + 11)]
                    is_on_ball_b = bool(np.any(win_c == b))
                    # Check DHO: carrier transitions s -> b near peak
                    win_pre_c = carrier_idx[max(0, t_peak - 15):t_peak + 3]
                    win_post_c = carrier_idx[t_peak:min(T, t_peak + 15)]
                    is_dho = bool(np.any(win_pre_c == s) and np.any(win_post_c == b) and dist_oo[t_peak, s, b] <= 2.65)
                    if is_dho:
                        is_on_ball_b = True

                    # Stricter kinematic & geometric checks for off-ball screens (reduce paint congestion FPs)
                    if not is_on_ball_b:
                        if (
                            off_spd[t_peak, s] > 2.05
                            or dist_oo[t_peak, s, b] > 2.15
                            or d_s_db[t_peak] > 1.95
                            or b_disp < 1.75
                            or off_spd[t_peak, s] > off_spd[t_peak, b] + 0.4
                        ):
                            continue
                        sx_p, sy_p = float(off_sm[t_peak, s, 0]), float(off_sm[t_peak, s, 1])
                        if np.hypot(sx_p - HOOP_X_M, sy_p - HOOP_Y_M) < 1.65:
                            continue

                    family = "on_ball" if is_on_ball_b else "off_ball"
                    subtype = _classify_subtype(family, off_sm[:, s], off_sm[:, b], t_peak, is_dho)

                    # Defenders at pre-screen (-10 frames = -0.4s)
                    t_pre = max(0, t_peak - 12)
                    t_post = min(T - 1, t_peak + 25)  # +1.0s
                    db_idx = int(matchup_def[t_pre, b])
                    ds_idx = int(matchup_def[t_pre, s])
                    if ds_idx == db_idx:
                        # Pick second-closest defender to screener
                        order_s = np.argsort(dist_od[t_pre, s])
                        ds_idx = int(order_s[1]) if int(order_s[0]) == db_idx else int(order_s[0])

                    coverage = _classify_coverage(
                        off_sm[:, s], off_sm[:, b], def_sm[:, ds_idx], def_sm[:, db_idx], t_peak
                    )

                    # Separation created for beneficiary
                    sep_before = float(np.min(dist_od[t_pre, b]))
                    sep_after = float(np.min(dist_od[t_post, b]))
                    sep_created = sep_after - sep_before

                    sx, sy = float(off_sm[t_peak, s, 0]), float(off_sm[t_peak, s, 1])
                    events.append({
                        "gameId": int(game_id),
                        "possessionId": str(meta["possessionId"]),
                        "chanceId": str(cid),
                        "period": int(meta["period"]),
                        "offTeamId": int(meta["offTeamId"]),
                        "defTeamId": int(meta["defTeamId"]),
                        "frame": int(frames[t_peak]),
                        "start_frame": int(frames[int(cl[0])]),
                        "end_frame": int(frames[int(cl[-1])]),
                        "duration_s": float((frames[int(cl[-1])] - frames[int(cl[0])] + 1) * DT),
                        "gameClock": float(game_clocks[t_peak]),
                        "shotClock": float(shot_clocks[t_peak]),
                        "screen_family": family,
                        "screen_subtype": subtype,
                        "screenerId": int(off_pids[s]),
                        "beneficiaryId": int(off_pids[b]),
                        "screenerDefId": int(def_pids[ds_idx]),
                        "beneficiaryDefId": int(def_pids[db_idx]),
                        "x_m": sx,
                        "y_m": sy,
                        "dist_hoop_m": float(np.hypot(sx - HOOP_X_M, sy - HOOP_Y_M)),
                        "fiba_zone": classify_fiba_zone(sx, sy),
                        "locationType": _classify_location_type(sx, sy),
                        "screener_speed_mps": float(off_spd[t_peak, s]),
                        "beneficiary_speed_mps": float(off_spd[t_peak, b]),
                        "dist_screener_beneficiary_m": float(dist_oo[t_peak, s, b]),
                        "dist_screener_def_m": float(d_s_db[t_peak]),
                        "sep_before_m": sep_before,
                        "sep_after_m": sep_after,
                        "separation_created_m": sep_created,
                        "coverage": coverage,
                    })

    if not events:
        return pd.DataFrame()

    df_ev = pd.DataFrame(events).sort_values(["frame", "chanceId"]).reset_index(drop=True)
    # Deduplicate simultaneous detections within same chance/frame window where roles swapped
    df_ev = _deduplicate_simultaneous(df_ev)
    return df_ev


def _deduplicate_simultaneous(df: pd.DataFrame, frame_tol: int = 45) -> pd.DataFrame:
    """Keep strongest interaction when same pair (s, b) or (b, s) triggers within frame_tol (1.8s cooldown)."""
    if df.empty:
        return df
    keep_rows: list[int] = []
    seen: list[tuple[str, frozenset[int], int]] = []
    # Sort by tighter proximity first
    order = df.assign(_score=df["dist_screener_beneficiary_m"] + df["dist_screener_def_m"]).sort_values("_score")
    for idx, r in order.iterrows():
        pair = frozenset((int(r["screenerId"]), int(r["beneficiaryId"])))
        cid = str(r["chanceId"])
        fr = int(r["frame"])
        conflict = any((sc == cid and sp == pair and abs(sfr - fr) <= frame_tol) for sc, sp, sfr in seen)
        if not conflict:
            keep_rows.append(idx)
            seen.append((cid, pair, fr))
    return df.loc[keep_rows].sort_values("frame").reset_index(drop=True)


def evaluate_against_dynamic_events(
    df_det: pd.DataFrame,
    picks: pd.DataFrame,
    off_ball: pd.DataFrame,
    handoffs: pd.DataFrame,
    frame_tol: int = 50,  # +/- 2.0 seconds (relaxed)
    strict_frame_tol: int = 25,  # +/- 1.0 second (strict exact pair)
) -> dict[str, Any]:
    """Compare 25fps kinematic detections against SkillCorner Dynamic Events ground truth.

    Reports both:
    - Relaxed matching (``+/- 2.0s``, exact pair preferred or same-chance ``screener | beneficiary``).
    - Strict matching (``+/- 1.0s``, exact ``(screenerId, beneficiaryId)`` pair only).
    """
    results: dict[str, Any] = {}

    def _match_family(det_sub: pd.DataFrame, gt_df: pd.DataFrame, s_col: str, b_col: str) -> dict[str, Any]:
        gt_valid = gt_df[gt_df["gameId"].isin(det_sub["gameId"].unique())].copy()
        if gt_valid.empty or det_sub.empty:
            empty_s = {"matched_gt": 0, "matched_det": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "frame_tol": strict_frame_tol}
            return {"gt_count": len(gt_valid), "det_count": len(det_sub), "matched_gt": 0, "matched_det": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "strict_1s": empty_s}

        det_by_game = {gid: g for gid, g in det_sub.groupby("gameId")}
        matched_det_indices: set[int] = set()
        gt_matched = 0
        strict_det_indices: set[int] = set()
        strict_gt_matched = 0
        cov_pairs: list[tuple[str, str]] = []

        for g_row in gt_valid.itertuples(index=False):
            gid = int(g_row.gameId)
            d_game = det_by_game.get(gid)
            if d_game is None:
                continue
            fr = int(g_row.frame)
            s_id = int(getattr(g_row, s_col))
            b_id = int(getattr(g_row, b_col))
            cid = g_row.chanceId
            f_diff = d_game["frame"].sub(fr).abs()

            # Strict: exact (screenerId, beneficiaryId) within +/- 1.0s
            strict_cand = d_game[
                (f_diff <= strict_frame_tol)
                & (d_game["screenerId"] == s_id)
                & (d_game["beneficiaryId"] == b_id)
            ]
            if not strict_cand.empty:
                s_best_idx = int(strict_cand["frame"].sub(fr).abs().idxmin())
                strict_gt_matched += 1
                strict_det_indices.add(s_best_idx)

            # Relaxed: exact pair within +/- 2.0s, fallback to same-chance screener OR beneficiary
            cand = d_game[
                (f_diff <= frame_tol)
                & (d_game["screenerId"] == s_id)
                & (d_game["beneficiaryId"] == b_id)
            ]
            if cand.empty:
                cand = d_game[
                    (d_game["chanceId"] == cid)
                    & (f_diff <= frame_tol)
                    & ((d_game["screenerId"] == s_id) | (d_game["beneficiaryId"] == b_id))
                ]
            if not cand.empty:
                best_idx = int(cand["frame"].sub(fr).abs().idxmin())
                gt_matched += 1
                matched_det_indices.add(best_idx)
                gt_cov = str(getattr(g_row, "scrDefType", getattr(g_row, "screenerDefType", "")))
                det_cov = str(det_sub.loc[best_idx, "coverage"])
                cov_pairs.append((gt_cov, det_cov))

        tp = gt_matched
        prec = len(matched_det_indices) / max(len(det_sub), 1)
        rec = tp / max(len(gt_valid), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)

        s_prec = len(strict_det_indices) / max(len(det_sub), 1)
        s_rec = strict_gt_matched / max(len(gt_valid), 1)
        s_f1 = 2 * s_prec * s_rec / max(s_prec + s_rec, 1e-9)

        return {
            "gt_count": int(len(gt_valid)),
            "det_count": int(len(det_sub)),
            "matched_gt": int(tp),
            "matched_det": int(len(matched_det_indices)),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "strict_1s": {
                "frame_tol": int(strict_frame_tol),
                "matched_gt": int(strict_gt_matched),
                "matched_det": int(len(strict_det_indices)),
                "precision": round(s_prec, 4),
                "recall": round(s_rec, 4),
                "f1": round(s_f1, 4),
            },
            "coverage_sample": pd.DataFrame(cov_pairs, columns=["gt_scr_cov", "det_cov"]).value_counts().head(12).to_dict() if cov_pairs else {},
        }

    # On-ball: compare against picks + handoffs combined
    gt_on = pd.concat([
        picks[["gameId", "chanceId", "frame", "screenerId", "ballhandlerId", "scrDefType"]].rename(columns={"ballhandlerId": "beneficiaryId"}),
        handoffs[["gameId", "chanceId", "frame", "setterId", "receiverId", "setterDefType"]].rename(
            columns={"setterId": "screenerId", "receiverId": "beneficiaryId", "setterDefType": "scrDefType"}
        ),
    ], ignore_index=True)

    results["on_ball"] = _match_family(
        df_det[df_det["screen_family"] == "on_ball"], gt_on, "screenerId", "beneficiaryId"
    )
    results["off_ball"] = _match_family(
        df_det[df_det["screen_family"] == "off_ball"], off_ball, "screenerId", "cutterId"
    )
    return results


def evaluate_saved_detections() -> dict[str, Any]:
    """Re-evaluate saved 25 fps detections against SkillCorner Dynamic Events without re-running detection."""
    micro_dir = PROCESSED_DIR / "micro"
    df_all = pd.read_parquet(micro_dir / "detected_screens_25fps.parquet")
    picks = pd.read_parquet(micro_dir / "picks.parquet")
    off_ball = pd.read_parquet(micro_dir / "off_ball_screens.parquet")
    handoffs = pd.read_parquet(micro_dir / "handoffs.parquet")
    eval_report = evaluate_against_dynamic_events(df_all, picks, off_ball, handoffs)
    for fam in ("on_ball", "off_ball"):
        if "coverage_sample" in eval_report[fam]:
            eval_report[fam]["coverage_sample"] = {
                f"{k[0]} -> {k[1]}": int(v) for k, v in eval_report[fam]["coverage_sample"].items()
            }
    with open(micro_dir / "screen_detector_eval.json", "w", encoding="utf-8") as fh:
        json.dump(eval_report, fh, indent=2)
    print("[Module 2] Evaluation vs SkillCorner Dynamic Events (relaxed +/-2s + strict +/-1s):")
    print(json.dumps(eval_report, indent=2))
    return eval_report


def run_all_games() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run 25fps screen detection across all 10 games and validate against Dynamic Events."""
    micro_dir = PROCESSED_DIR / "micro"
    df_chances = pd.read_parquet(micro_dir / "chances.parquet")
    df_matches = pd.read_parquet(micro_dir / "matches.parquet")
    picks = pd.read_parquet(micro_dir / "picks.parquet")
    off_ball = pd.read_parquet(micro_dir / "off_ball_screens.parquet")
    handoffs = pd.read_parquet(micro_dir / "handoffs.parquet")

    all_det: list[pd.DataFrame] = []
    for gid in sorted(df_matches["id"].astype(int).tolist()):
        print(f"[Module 2] Detecting 25fps screens for game {gid}...")
        det_g = detect_screens_in_game(gid, df_chances=df_chances[df_chances["gameId"] == gid])
        print(f"  -> detected {len(det_g)} screens (on_ball={(det_g['screen_family']=='on_ball').sum()}, off_ball={(det_g['screen_family']=='off_ball').sum()})")
        all_det.append(det_g)

    df_all = pd.concat(all_det, ignore_index=True)
    out_path = micro_dir / "detected_screens_25fps.parquet"
    df_all.to_parquet(out_path, index=False)

    eval_report = evaluate_against_dynamic_events(df_all, picks, off_ball, handoffs)
    # Convert tuple keys in coverage_sample for JSON serialization
    for fam in ("on_ball", "off_ball"):
        if "coverage_sample" in eval_report[fam]:
            eval_report[fam]["coverage_sample"] = {
                f"{k[0]} -> {k[1]}": int(v) for k, v in eval_report[fam]["coverage_sample"].items()
            }
    with open(micro_dir / "screen_detector_eval.json", "w", encoding="utf-8") as fh:
        json.dump(eval_report, fh, indent=2)

    print("[Module 2] Summary by subtype & coverage:")
    print(df_all.groupby(["screen_family", "screen_subtype"]).size())
    print(df_all.groupby(["screen_family", "coverage"]).size())
    print("[Module 2] Evaluation vs SkillCorner Dynamic Events:", json.dumps(eval_report, indent=2))
    return df_all, eval_report


if __name__ == "__main__":
    run_all_games()
