"""Tactical post-screen decision engine using spatial xP, dynamic projection, and historical Delta xP."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    HOOP_X_M,
    HOOP_Y_M,
    MODELS_DIR,
    PAINT_X_MAX_M,
    PAINT_Y_HALF_M,
    PROCESSED_DIR,
    is_three_pointer_fiba,
)
from src.delayed_advantage import CAT_DELAYED_1, CAT_DELAYED_2, CAT_DIRECT, CAT_TWO_MAN_1P
from src.xp_model import FEATURE_COLS

OFF_ROLES = [
    "Porteur",
    "Poseur",
    "Aile faible",
    "Corner fort",
    "Corner faible",
]

DEF_ROLES = [
    "Déf. Porteur",
    "Déf. Poseur",
    "Déf. Aile faible",
    "Déf. Corner fort",
    "Déf. Corner faible",
]

SCREEN_TYPES = [
    "Pick & Roll",
    "Pick & Pop",
    "DHO",
    "Pin-down",
    "Flare",
    "Back-screen",
]

DEFENSE_TYPES = [
    "Drop/Soft",
    "Switch",
    "Hedge/Show",
    "Blitz",
    "Over",
    "Under",
]

PRESETS: dict[str, dict[str, dict[str, tuple[float, float]]]] = {
    "5-Out PnR Haut": {
        "off": {
            "Porteur": (-6.4, 0.8),
            "Poseur": (-7.1, 1.8),
            "Aile faible": (-7.2, -4.6),
            "Corner fort": (-12.5, 6.9),
            "Corner faible": (-12.6, -6.9),
        },
        "def": {
            "Déf. Porteur": (-7.3, 0.9),
            "Déf. Poseur": (-8.9, 1.2),
            "Déf. Aile faible": (-8.2, -3.5),
            "Déf. Corner fort": (-12.1, 5.4),
            "Déf. Corner faible": (-11.6, -4.4),
        },
    },
    "Horns (2 poseurs)": {
        "off": {
            "Porteur": (-6.0, 0.0),
            "Poseur": (-7.2, 2.2),
            "Aile faible": (-7.2, -2.2),
            "Corner fort": (-12.8, 6.8),
            "Corner faible": (-12.8, -6.8),
        },
        "def": {
            "Déf. Porteur": (-7.1, 0.1),
            "Déf. Poseur": (-8.3, 1.7),
            "Déf. Aile faible": (-8.5, -1.8),
            "Déf. Corner fort": (-12.2, 5.3),
            "Déf. Corner faible": (-12.0, -5.0),
        },
    },
    "Corner-Filled PnR Aile": {
        "off": {
            "Porteur": (-7.4, 4.4),
            "Poseur": (-8.2, 3.2),
            "Aile faible": (-6.8, -2.8),
            "Corner fort": (-12.7, 6.9),
            "Corner faible": (-12.6, -6.9),
        },
        "def": {
            "Déf. Porteur": (-8.4, 4.0),
            "Déf. Poseur": (-9.8, 2.0),
            "Déf. Aile faible": (-8.1, -1.8),
            "Déf. Corner fort": (-12.2, 5.2),
            "Déf. Corner faible": (-11.5, -3.8),
        },
    },
}


@lru_cache(maxsize=1)
def _load_xp_bundle() -> dict[str, Any]:
    """Load trained LightGBM xP model and isotonic calibrator."""
    return joblib.load(MODELS_DIR / "xp_lgbm.joblib")


def load_possession_snapshot(
    game_id: int,
    screen_frame: int,
    off_team_id: int,
    screener_id: int | float,
    beneficiary_id: int | float,
) -> dict[str, dict[str, tuple[float, float]]] | None:
    """Extract 5 offensive and 5 defensive player positions (FIBA meters) at screen_frame."""
    tr_path = PROCESSED_DIR / "tracking" / f"{int(game_id)}.parquet"
    if not tr_path.exists():
        return None
    df_tr = pd.read_parquet(tr_path)
    fr = df_tr[df_tr["frameIdx"] == int(screen_frame)]
    if fr.empty:
        avail = df_tr["frameIdx"].unique()
        if len(avail) == 0:
            return None
        nearest_f = int(avail[np.argmin(np.abs(avail - int(screen_frame)))])
        fr = df_tr[df_tr["frameIdx"] == nearest_f]

    players = fr[fr["is_ball"] == False].copy()
    if players.empty:
        return None

    off_p = players[players["teamId"] == off_team_id].copy()
    def_p = players[players["teamId"] != off_team_id].copy()
    if len(off_p) < 2 or len(def_p) < 2:
        return None

    if off_p["x_m"].mean() > 0:
        off_p["x_m"] = -off_p["x_m"]
        off_p["y_m"] = -off_p["y_m"]
        def_p["x_m"] = -def_p["x_m"]
        def_p["y_m"] = -def_p["y_m"]

    off_p["x_m"] = off_p["x_m"].clip(-13.8, -0.2)
    off_p["y_m"] = off_p["y_m"].clip(-7.3, 7.3)
    def_p["x_m"] = def_p["x_m"].clip(-13.8, -0.2)
    def_p["y_m"] = def_p["y_m"].clip(-7.3, 7.3)

    off_dict: dict[str, tuple[float, float]] = {}
    used_idx = set()

    for role, pid in [("Porteur", beneficiary_id), ("Poseur", screener_id)]:
        if pd.notna(pid):
            match = off_p[off_p["playerId"] == int(pid)]
            if not match.empty:
                r0 = match.iloc[0]
                off_dict[role] = (round(float(r0["x_m"]), 2), round(float(r0["y_m"]), 2))
                used_idx.add(match.index[0])

    rem_off = off_p.drop(index=list(used_idx)).sort_values("y_m")
    rem_roles = [r for r in OFF_ROLES if r not in off_dict]
    for role, (_, row) in zip(rem_roles, rem_off.iterrows()):
        off_dict[role] = (round(float(row["x_m"]), 2), round(float(row["y_m"]), 2))

    for role in OFF_ROLES:
        if role not in off_dict:
            off_dict[role] = PRESETS["5-Out PnR Haut"]["off"][role]

    def_dict: dict[str, tuple[float, float]] = {}
    avail_def = def_p.copy()
    for off_role, def_role in zip(OFF_ROLES, DEF_ROLES):
        if avail_def.empty:
            def_dict[def_role] = PRESETS["5-Out PnR Haut"]["def"][def_role]
            continue
        ox, oy = off_dict[off_role]
        dists = np.hypot(avail_def["x_m"] - ox, avail_def["y_m"] - oy)
        best_i = dists.idxmin()
        row = avail_def.loc[best_i]
        def_dict[def_role] = (round(float(row["x_m"]), 2), round(float(row["y_m"]), 2))
        avail_def = avail_def.drop(index=[best_i])

    return {"off": off_dict, "def": def_dict}


def _move_toward(
    src_xy: tuple[float, float],
    dst_xy: tuple[float, float],
    dist_m: float,
    min_stop_m: float = 0.0,
) -> tuple[float, float]:
    """Move src_xy toward dst_xy by at most dist_m, stopping at least min_stop_m from dst_xy."""
    sx, sy = src_xy
    dx, dy = dst_xy[0] - sx, dst_xy[1] - sy
    total = float(np.hypot(dx, dy))
    if total <= min_stop_m + 1e-6:
        return src_xy
    step = min(dist_m, total - min_stop_m)
    ratio = step / total
    return (round(sx + dx * ratio, 2), round(sy + dy * ratio, 2))


def _compute_xp_for_candidate(
    shooter_xy: tuple[float, float],
    teammates_xy: list[tuple[float, float]],
    defenders_xy: list[tuple[float, float]],
    shot_clock: float,
    is_catch_and_shoot: bool,
    dribbles_before: float | None = None,
    shooter_speed_mps: float | None = None,
    shooter_radial_vel_mps: float | None = None,
    shooter_lateral_speed_mps: float | None = None,
) -> float:
    """Compute contextual xP for a candidate shooter position using the trained xP model."""
    sx, sy = shooter_xy
    dist_h = float(np.hypot(sx - HOOP_X_M, sy - HOOP_Y_M))
    angle_abs = float(np.abs(np.degrees(np.arctan2(sy - HOOP_Y_M, sx - HOOP_X_M))))
    is_3 = int(bool(is_three_pointer_fiba(sx, sy)))
    in_paint = int((sx <= PAINT_X_MAX_M) and (abs(sy) <= PAINT_Y_HALF_M))

    def_arr = np.asarray(defenders_xy, dtype=float)
    def_dists = np.sort(np.hypot(def_arr[:, 0] - sx, def_arr[:, 1] - sy))
    closest_d = float(def_dists[0]) if len(def_dists) >= 1 else 6.0
    second_d = float(def_dists[1]) if len(def_dists) >= 2 else closest_d + 2.0

    nearest_idx = int(np.argmin(np.hypot(def_arr[:, 0] - sx, def_arr[:, 1] - sy)))
    dx_d, dy_d = def_arr[nearest_idx, 0] - sx, def_arr[nearest_idx, 1] - sy
    hx, hy = HOOP_X_M - sx, HOOP_Y_M - sy
    h_norm = float(np.hypot(hx, hy)) + 1e-6
    d_norm = float(np.hypot(dx_d, dy_d)) + 1e-6
    cos_a = float(np.clip((dx_d * hx + dy_d * hy) / (d_norm * h_norm), -1.0, 1.0))
    contest_angle = float(np.degrees(np.arccos(cos_a)))
    corridor_pressure = float(max(0.0, cos_a) / (closest_d + 0.5))

    def_in_paint = int(np.sum((def_arr[:, 0] <= PAINT_X_MAX_M) & (np.abs(def_arr[:, 1]) <= PAINT_Y_HALF_M)))
    off_arr = np.asarray(teammates_xy + [shooter_xy], dtype=float)
    off_in_paint = int(np.sum((off_arr[:, 0] <= PAINT_X_MAX_M) & (np.abs(off_arr[:, 1]) <= PAINT_Y_HALF_M)))

    tm_arr = np.asarray(teammates_xy, dtype=float)
    nearest_tm = float(np.min(np.hypot(tm_arr[:, 0] - sx, tm_arr[:, 1] - sy))) if len(tm_arr) else 4.0

    feat_row = {
        "dist_hoop_m": dist_h,
        "angle_abs_deg": angle_abs,
        "is_three": is_3,
        "in_paint": in_paint,
        "closest_def_dist_m": closest_d,
        "second_def_dist_m": second_d,
        "def_closing_speed_mps": 1.2 if closest_d < 2.2 else 0.5,
        "contest_angle_deg": contest_angle,
        "contest_corridor_pressure": corridor_pressure,
        "shooter_speed_mps": shooter_speed_mps if shooter_speed_mps is not None else (1.4 if is_catch_and_shoot else 2.2),
        "shooter_radial_vel_mps": shooter_radial_vel_mps if shooter_radial_vel_mps is not None else (0.0 if is_catch_and_shoot else 0.6),
        "shooter_lateral_speed_mps": shooter_lateral_speed_mps if shooter_lateral_speed_mps is not None else (0.6 if is_catch_and_shoot else 1.4),
        "def_in_paint_count": def_in_paint,
        "off_in_paint_count": off_in_paint,
        "nearest_teammate_dist_m": nearest_tm,
        "shot_clock": float(shot_clock),
        "is_transition": 0,
        "dribbles_before": dribbles_before if dribbles_before is not None else (0.0 if is_catch_and_shoot else 2.0),
        "release_time_s": 0.65 if is_catch_and_shoot else 0.95,
        "catch_and_shoot": int(is_catch_and_shoot),
    }

    bundle = _load_xp_bundle()
    X_cand = pd.DataFrame([feat_row])[FEATURE_COLS]
    p_raw = float(bundle["model"].predict_proba(X_cand)[:, 1][0])
    p_cal = float(bundle["calibrator"].predict([p_raw])[0])
    return p_cal * (3.0 if is_3 else 2.0)


def passing_lane_clearance(
    p_from: tuple[float, float],
    p_to: tuple[float, float],
    defenders: list[tuple[float, float]],
) -> tuple[float, float]:
    """Return (min_defender_dist_to_pass_segment_m, pass_feasibility_factor in [0.40, 1.0])."""
    a = np.asarray(p_from, dtype=float)
    b = np.asarray(p_to, dtype=float)
    ab = b - a
    ab_len2 = float(np.dot(ab, ab))
    if ab_len2 < 1e-6:
        return 3.0, 1.0

    min_d = 99.0
    for d_xy in defenders:
        p = np.asarray(d_xy, dtype=float)
        t = float(np.clip(np.dot(p - a, ab) / ab_len2, 0.0, 1.0))
        proj = a + t * ab
        dist = float(np.hypot(*(p - proj)))
        if dist < min_d:
            min_d = dist

    feas = float(np.clip(0.40 + 0.60 * ((min_d - 0.35) / 1.45), 0.40, 1.0))
    return min_d, feas


def _empirical_lift_lookup(
    df_delayed: pd.DataFrame,
    screen_type: str,
    defense_type: str,
) -> dict[str, tuple[float, int]]:
    """Lookup historical mean Delta xP and sample size per delay category for (screen_type, defense_type)."""
    sub = df_delayed[
        (df_delayed["screen_subtype"] == screen_type)
        & (df_delayed["screen_coverage"] == defense_type)
    ]
    if len(sub) < 12:
        sub = df_delayed[df_delayed["screen_subtype"] == screen_type]

    out: dict[str, tuple[float, int]] = {}
    for cat in [CAT_DIRECT, CAT_TWO_MAN_1P, CAT_DELAYED_1, CAT_DELAYED_2]:
        c_sub = sub[sub["delay_category"] == cat]
        n = int(len(c_sub))
        if n > 0:
            out[cat] = (float(c_sub["delta_xp"].mean()), n)
        else:
            global_c = df_delayed[df_delayed["delay_category"] == cat]
            out[cat] = (float(global_c["delta_xp"].mean()) if not global_c.empty else 0.0, 0)
    return out


def _project_defenders_for_drive(
    def_list: list[tuple[float, float]],
    target_xy: tuple[float, float],
    drive_end_xy: tuple[float, float],
) -> list[tuple[float, float]]:
    """Simulate ~1s defensive rotation during a closeout drive: primary trails, nearest help rotates to paint."""
    arr = list(def_list)
    d_to_rec = [np.hypot(d[0] - target_xy[0], d[1] - target_xy[1]) for d in arr]
    prim_i = int(np.argmin(d_to_rec))
    arr[prim_i] = _move_toward(arr[prim_i], drive_end_xy, 0.7, min_stop_m=0.8)

    d_to_end = [
        (np.hypot(d[0] - drive_end_xy[0], d[1] - drive_end_xy[1]) if i != prim_i else 999.0)
        for i, d in enumerate(arr)
    ]
    help_i = int(np.argmin(d_to_end))
    arr[help_i] = _move_toward(arr[help_i], drive_end_xy, 1.35, min_stop_m=0.7)
    return arr


def _project_defenders_for_2_passes(
    def_list: list[tuple[float, float]],
    target_xy: tuple[float, float],
) -> list[tuple[float, float]]:
    """Simulate ~1.4s closeout rotation toward the final 2-pass shooter."""
    arr = list(def_list)
    d_to_rec = [np.hypot(d[0] - target_xy[0], d[1] - target_xy[1]) for d in arr]
    close_i = int(np.argmin(d_to_rec))
    arr[close_i] = _move_toward(arr[close_i], target_xy, 0.9, min_stop_m=0.85)
    return arr


def evaluate_tactical_choices(
    off_players: dict[str, tuple[float, float]],
    def_players: dict[str, tuple[float, float]],
    screen_type: str,
    defense_type: str,
    shot_clock: float,
    df_delayed: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate 0-pass, 1-pass (Roll/Pop, C&S, Pass->Drive), and 2-pass options."""
    def_list = list(def_players.values())
    emp = _empirical_lift_lookup(df_delayed, screen_type, defense_type)
    handler_xy = off_players["Porteur"]

    rows: list[dict[str, Any]] = []
    xp_by_role: dict[str, float] = {}

    # 1. 0 pass: Porteur direct shot
    xp_handler = _compute_xp_for_candidate(
        handler_xy,
        [xy for r, xy in off_players.items() if r != "Porteur"],
        def_list,
        shot_clock,
        is_catch_and_shoot=False,
    )
    xp_by_role["Porteur"] = xp_handler
    dxp_0, n_0 = emp[CAT_DIRECT]
    rows.append({
        "role": "Porteur",
        "action_type": "direct",
        "relay_role": None,
        "end_xy": handler_xy,
        "Option": "0 passe — Tir direct (Porteur)",
        "Passes": 0,
        "xP géométrique": round(xp_handler, 3),
        "Faisabilité passe": 1.00,
        "Couloir déf. (m)": np.nan,
        "ΔxP hist. (écran×déf.)": round(dxp_0, 4),
        "N obs.": n_0,
        "Score tactique": round(xp_handler + 0.35 * dxp_0, 3),
    })

    # 2. 1 pass: Poseur (Roll vs Pop dynamic distinction)
    screener_xy = off_players["Poseur"]
    scr_dist_h = float(np.hypot(screener_xy[0] - HOOP_X_M, screener_xy[1] - HOOP_Y_M))
    is_roll = (screen_type == "Pick & Roll") or (scr_dist_h <= 5.0 and screen_type != "Pick & Pop")
    if is_roll:
        roll_xy = _move_toward(screener_xy, (HOOP_X_M, HOOP_Y_M), 1.6, min_stop_m=1.1)
        def_roll = _project_defenders_for_drive(def_list, screener_xy, roll_xy)
        xp_scr = _compute_xp_for_candidate(
            roll_xy,
            [xy for r, xy in off_players.items() if r != "Poseur"],
            def_roll,
            max(2.0, shot_clock - 1.0),
            is_catch_and_shoot=False,
            dribbles_before=0.0,
            shooter_speed_mps=2.8,
            shooter_radial_vel_mps=2.2,
            shooter_lateral_speed_mps=0.8,
        )
        scr_label = "1 passe — Poseur (Roll au cercle)"
        scr_end_xy = roll_xy
        scr_action = "roll"
    else:
        xp_scr = _compute_xp_for_candidate(
            screener_xy,
            [xy for r, xy in off_players.items() if r != "Poseur"],
            def_list,
            max(2.0, shot_clock - 0.8),
            is_catch_and_shoot=True,
        )
        scr_label = "1 passe — Poseur (Pop C&S)"
        scr_end_xy = screener_xy
        scr_action = "1p_cs"

    xp_by_role["Poseur"] = xp_scr
    lane_scr, feas_scr = passing_lane_clearance(handler_xy, scr_end_xy, def_list)
    dxp_duo, n_duo = emp[CAT_TWO_MAN_1P]
    rows.append({
        "role": "Poseur",
        "action_type": scr_action,
        "relay_role": None,
        "end_xy": scr_end_xy,
        "Option": scr_label,
        "Passes": 1,
        "xP géométrique": round(xp_scr, 3),
        "Faisabilité passe": round(feas_scr, 2),
        "Couloir déf. (m)": round(lane_scr, 2),
        "ΔxP hist. (écran×déf.)": round(dxp_duo, 4),
        "N obs.": n_duo,
        "Score tactique": round(xp_scr * feas_scr + 0.35 * dxp_duo, 3),
    })

    # 3. 1 pass C&S, 1 pass -> Drive, and 2 passes (Renversement) for perimeter teammates
    dxp_1p, n_1p = emp[CAT_DELAYED_1]
    dxp_2p, n_2p = emp[CAT_DELAYED_2]
    perim_roles = ["Aile faible", "Corner fort", "Corner faible"]

    for role in perim_roles:
        cand_xy = off_players[role]
        others = [xy for r, xy in off_players.items() if r != role]
        lane_m, feas = passing_lane_clearance(handler_xy, cand_xy, def_list)

        # 3a. 1 pass Catch & Shoot
        xp_cs = _compute_xp_for_candidate(cand_xy, others, def_list, max(2.0, shot_clock - 0.8), is_catch_and_shoot=True)
        xp_by_role[role] = xp_cs
        rows.append({
            "role": role,
            "action_type": "1p_cs",
            "relay_role": None,
            "end_xy": cand_xy,
            "Option": f"1 passe — {role} (C&S)",
            "Passes": 1,
            "xP géométrique": round(xp_cs, 3),
            "Faisabilité passe": round(feas, 2),
            "Couloir déf. (m)": round(lane_m, 2),
            "ΔxP hist. (écran×déf.)": round(dxp_1p, 4),
            "N obs.": n_1p,
            "Score tactique": round(xp_cs * feas + 0.35 * dxp_1p, 3),
        })

        # 3b. 1 pass -> Drive (attacking closeout) if shooter starts outside paint (> 4.5m)
        dist_h = float(np.hypot(cand_xy[0] - HOOP_X_M, cand_xy[1] - HOOP_Y_M))
        if dist_h > 4.5:
            drive_end = _move_toward(cand_xy, (HOOP_X_M, HOOP_Y_M), 2.8, min_stop_m=1.3)
            def_drv = _project_defenders_for_drive(def_list, cand_xy, drive_end)
            _, drv_clear = passing_lane_clearance(cand_xy, drive_end, def_drv)
            xp_drv = _compute_xp_for_candidate(
                drive_end,
                others,
                def_drv,
                max(2.0, shot_clock - 1.8),
                is_catch_and_shoot=False,
                dribbles_before=2.0,
                shooter_speed_mps=3.4,
                shooter_radial_vel_mps=2.6,
                shooter_lateral_speed_mps=1.0,
            )
            eff_feas = feas * (0.55 + 0.45 * drv_clear)
            rows.append({
                "role": role,
                "action_type": "drive",
                "relay_role": None,
                "end_xy": drive_end,
                "Option": f"1 passe → Drive ({role})",
                "Passes": 1,
                "xP géométrique": round(xp_drv, 3),
                "Faisabilité passe": round(eff_feas, 2),
                "Couloir déf. (m)": round(lane_m, 2),
                "ΔxP hist. (écran×déf.)": round(dxp_1p, 4),
                "N obs.": n_1p,
                "Score tactique": round(xp_drv * eff_feas + 0.35 * dxp_1p, 3),
            })

        # 3c. 2 passes (Renversement: Porteur -> best Relay -> Target)
        best_relay = None
        best_2p_feas = -1.0
        best_2p_lane = 0.0
        for relay in [r for r in OFF_ROLES if r not in ("Porteur", role)]:
            r_xy = off_players[relay]
            l1, f1 = passing_lane_clearance(handler_xy, r_xy, def_list)
            l2, f2 = passing_lane_clearance(r_xy, cand_xy, def_list)
            comb_f = f1 * f2
            if comb_f > best_2p_feas:
                best_2p_feas = comb_f
                best_relay = relay
                best_2p_lane = min(l1, l2)

        def_2p = _project_defenders_for_2_passes(def_list, cand_xy)
        xp_2p = _compute_xp_for_candidate(cand_xy, others, def_2p, max(2.0, shot_clock - 1.6), is_catch_and_shoot=True)
        rows.append({
            "role": role,
            "action_type": "2p",
            "relay_role": best_relay,
            "end_xy": cand_xy,
            "Option": f"2 passes — via {best_relay} → {role}",
            "Passes": 2,
            "xP géométrique": round(xp_2p, 3),
            "Faisabilité passe": round(best_2p_feas, 2),
            "Couloir déf. (m)": round(best_2p_lane, 2),
            "ΔxP hist. (écran×déf.)": round(dxp_2p, 4),
            "N obs.": n_2p,
            "Score tactique": round(xp_2p * best_2p_feas + 0.35 * dxp_2p, 3),
        })

    df_ranked = pd.DataFrame(rows).sort_values("Score tactique", ascending=False).reset_index(drop=True)
    best = df_ranked.iloc[0]

    summary = {
        "best_role": str(best["role"]),
        "best_action_type": str(best["action_type"]),
        "best_relay": best["relay_role"],
        "best_end_xy": tuple(best["end_xy"]),
        "best_option": str(best["Option"]),
        "best_passes": int(best["Passes"]),
        "best_score": float(best["Score tactique"]),
        "best_xp": float(best["xP géométrique"]),
        "xp_by_role": xp_by_role,
        "delayed_2p_dxp": float(dxp_2p),
        "delayed_2p_n": int(n_2p),
        "emp_by_cat": emp,
    }
    return df_ranked, summary
