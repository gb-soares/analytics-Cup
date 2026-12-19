"""Post-screen What-If tactical spacing simulator (heuristic physics + spatial xP model).

Clearly framed as an interactive **What-If geometric simulator**, NOT a causal oracle:
- Uses the trained 17-feature pure spatial ``xP`` ensemble (``predict_make_prob``).
- Projects defender closeouts/help rotations using transparent, user-tunable heuristic
  displacement parameters (``DEFAULT_SIM_PARAMS``).
- Applies Empirical Bayes shrinkage (``prior_k = 20``) to historical ``(screen × coverage)``
  context priors so small cells never distort recommendations.
- Includes ``validate_simulator_on_real_possessions`` to backtest simulated vs. actual ``xP``
  and pass-vs-shoot decision alignment on real 25 fps half-court possessions.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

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
from src.xp_model import FEATURE_COLS, predict_make_prob

OFF_ROLES: list[str] = [
    "Ball Handler",
    "Screener",
    "Weakside Wing",
    "Strongside Corner",
    "Weakside Corner",
]

DEF_ROLES: list[str] = [
    "Def. Ball Handler",
    "Def. Screener",
    "Def. Weakside Wing",
    "Def. Strongside Corner",
    "Def. Weakside Corner",
]

SCREEN_TYPES: list[str] = [
    "Pick & Roll",
    "Pick & Pop",
    "DHO",
    "Pin-down",
    "Flare",
    "Back-screen",
]

DEFENSE_TYPES: list[str] = [
    "Drop/Soft",
    "Switch",
    "Hedge/Show",
    "Blitz",
    "Over",
    "Under",
]

DEFAULT_SIM_PARAMS: dict[str, float] = {
    "closeout_speed_mps": 1.2,      # Assumed defender closing speed when d < 2.2 m
    "open_closing_speed_mps": 0.5,  # Assumed defender closing speed when d >= 2.2 m
    "drive_primary_trail_m": 0.70,  # Primary defender recovery during ~1 s drive
    "drive_help_shift_m": 1.35,     # Nearest help defender rotation toward drive end
    "two_pass_closeout_m": 0.90,    # Defender rotation toward final 2-pass shooter (~1.4 s)
    "empirical_prior_weight": 0.25, # Weight on EB-shrunk historical (screen × coverage) ΔxP
    "eb_prior_k": 20.0,             # Empirical Bayes shrinkage strength (pseudo-shots)
}

PRESETS: dict[str, dict[str, dict[str, tuple[float, float]]]] = {
    "5-Out High PnR": {
        "off": {
            "Ball Handler": (-6.4, 0.8),
            "Screener": (-7.1, 1.8),
            "Weakside Wing": (-7.2, -4.6),
            "Strongside Corner": (-12.5, 6.9),
            "Weakside Corner": (-12.6, -6.9),
        },
        "def": {
            "Def. Ball Handler": (-7.3, 0.9),
            "Def. Screener": (-8.9, 1.2),
            "Def. Weakside Wing": (-8.2, -3.5),
            "Def. Strongside Corner": (-12.1, 5.4),
            "Def. Weakside Corner": (-11.6, -4.4),
        },
    },
    "Horns (2 Screeners)": {
        "off": {
            "Ball Handler": (-6.0, 0.0),
            "Screener": (-7.2, 2.2),
            "Weakside Wing": (-7.2, -2.2),
            "Strongside Corner": (-12.8, 6.8),
            "Weakside Corner": (-12.8, -6.8),
        },
        "def": {
            "Def. Ball Handler": (-7.1, 0.1),
            "Def. Screener": (-8.3, 1.7),
            "Def. Weakside Wing": (-8.5, -1.8),
            "Def. Strongside Corner": (-12.2, 5.3),
            "Def. Weakside Corner": (-12.0, -5.0),
        },
    },
    "Corner-Filled Wing PnR": {
        "off": {
            "Ball Handler": (-7.4, 4.4),
            "Screener": (-8.2, 3.2),
            "Weakside Wing": (-6.8, -2.8),
            "Strongside Corner": (-12.7, 6.9),
            "Weakside Corner": (-12.6, -6.9),
        },
        "def": {
            "Def. Ball Handler": (-8.4, 4.0),
            "Def. Screener": (-9.8, 2.0),
            "Def. Weakside Wing": (-8.1, -1.8),
            "Def. Strongside Corner": (-12.2, 5.2),
            "Def. Weakside Corner": (-11.5, -3.8),
        },
    },
}


@lru_cache(maxsize=1)
def _load_xp_bundle() -> dict[str, Any]:
    """Load trained pure spatial xP model bundle."""
    return joblib.load(MODELS_DIR / "xp_lgbm.joblib")


@lru_cache(maxsize=4)
def _load_tracking_game_cached(game_id: int) -> pd.DataFrame:
    """Cache per-game 25 fps tracking Parquet (minimal columns) to avoid repeated disk reads."""
    tr_path = PROCESSED_DIR / "tracking" / f"{int(game_id)}.parquet"
    if not tr_path.exists():
        return pd.DataFrame()
    want_cols = ["frameIdx", "entity_type", "teamId", "playerId", "x_m", "y_m", "x_off_m", "y_off_m", "chanceId"]
    # Guard against synthetic test Parquets that may omit x_off_m/y_off_m/chanceId
    df = pd.read_parquet(tr_path)
    keep = [c for c in want_cols if c in df.columns]
    return df[keep]


def load_possession_snapshot(
    game_id: int,
    screen_frame: int,
    off_team_id: int,
    screener_id: int | float,
    beneficiary_id: int | float,
    tracking_df: pd.DataFrame | None = None,
) -> dict[str, dict[str, tuple[float, float]]] | None:
    """Extract 5 offensive and 5 defensive player positions (FIBA meters) at ``screen_frame``.

    Uses ``entity_type != 'ball'`` (fixing the former ``KeyError: 'is_ball'`` bug) and prefers
    pre-oriented ``x_off_m / y_off_m`` coordinates when finite.
    """
    df_tr = tracking_df if tracking_df is not None else _load_tracking_game_cached(int(game_id))
    if df_tr.empty:
        return None

    fr = df_tr[df_tr["frameIdx"] == int(screen_frame)]
    if fr.empty:
        avail = df_tr["frameIdx"].unique()
        if len(avail) == 0:
            return None
        nearest_f = int(avail[np.argmin(np.abs(avail - int(screen_frame)))])
        fr = df_tr[df_tr["frameIdx"] == nearest_f]

    players = fr[fr["entity_type"] != "ball"].copy()
    if players.empty:
        return None

    use_off_cols = (
        "x_off_m" in players.columns
        and "y_off_m" in players.columns
        and players["x_off_m"].notna().all()
        and players["y_off_m"].notna().all()
    )
    if use_off_cols:
        players["px"] = players["x_off_m"].astype(float)
        players["py"] = players["y_off_m"].astype(float)
    else:
        players["px"] = players["x_m"].astype(float)
        players["py"] = players["y_m"].astype(float)

    off_p = players[players["teamId"] == off_team_id].copy()
    def_p = players[players["teamId"] != off_team_id].copy()
    if len(off_p) < 2 or len(def_p) < 2:
        return None

    # Ensure offensive hoop is always on the negative X side
    if float(off_p["px"].mean()) > 0.0:
        off_p["px"] = -off_p["px"]
        off_p["py"] = -off_p["py"]
        def_p["px"] = -def_p["px"]
        def_p["py"] = -def_p["py"]

    off_p["px"] = off_p["px"].clip(-13.8, -0.2)
    off_p["py"] = off_p["py"].clip(-7.3, 7.3)
    def_p["px"] = def_p["px"].clip(-13.8, -0.2)
    def_p["py"] = def_p["py"].clip(-7.3, 7.3)

    off_dict: dict[str, tuple[float, float]] = {}
    used_idx: set[Any] = set()
    default_off = PRESETS["5-Out High PnR"]["off"]
    default_def = PRESETS["5-Out High PnR"]["def"]

    for role, pid in [("Ball Handler", beneficiary_id), ("Screener", screener_id)]:
        if pd.notna(pid):
            match = off_p[off_p["playerId"] == int(pid)]
            if not match.empty:
                r0 = match.iloc[0]
                off_dict[role] = (round(float(r0["px"]), 2), round(float(r0["py"]), 2))
                used_idx.add(match.index[0])

    rem_off = off_p.drop(index=list(used_idx)).sort_values("py")
    rem_roles = [r for r in OFF_ROLES if r not in off_dict]
    for role, row in zip(rem_roles, rem_off.itertuples(index=False)):
        off_dict[role] = (round(float(row.px), 2), round(float(row.py), 2))

    for role in OFF_ROLES:
        if role not in off_dict:
            off_dict[role] = default_off[role]

    def_dict: dict[str, tuple[float, float]] = {}
    avail_def = def_p.copy()
    for off_role, def_role in zip(OFF_ROLES, DEF_ROLES):
        if avail_def.empty:
            def_dict[def_role] = default_def[def_role]
            continue
        ox, oy = off_dict[off_role]
        dists = np.hypot(avail_def["px"] - ox, avail_def["py"] - oy)
        best_i = dists.idxmin()
        row = avail_def.loc[best_i]
        def_dict[def_role] = (round(float(row["px"]), 2), round(float(row["py"]), 2))
        avail_def = avail_def.drop(index=[best_i])

    return {"off": off_dict, "def": def_dict}


def _move_toward(
    src_xy: tuple[float, float],
    dst_xy: tuple[float, float],
    dist_m: float,
    min_stop_m: float = 0.0,
) -> tuple[float, float]:
    """Move ``src_xy`` toward ``dst_xy`` by at most ``dist_m``, stopping >= ``min_stop_m`` away."""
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
    sim_params: dict[str, float] | None = None,
    shooter_speed_mps: float | None = None,
    shooter_radial_vel_mps: float | None = None,
    shooter_lateral_speed_mps: float | None = None,
    bundle: dict[str, Any] | None = None,
) -> float:
    """Compute contextual spatial xP for a candidate shooter location (mediator-free 17 features)."""
    params = {**DEFAULT_SIM_PARAMS, **(sim_params or {})}
    sx, sy = shooter_xy
    dist_h = float(np.hypot(sx - HOOP_X_M, sy - HOOP_Y_M))
    angle_abs = float(np.abs(np.degrees(np.arctan2(sy - HOOP_Y_M, sx - HOOP_X_M))))
    is_3 = int(bool(is_three_pointer_fiba(sx, sy)))
    in_paint = int((sx <= PAINT_X_MAX_M) and (abs(sy) <= PAINT_Y_HALF_M))

    def_arr = np.asarray(defenders_xy, dtype=float)
    def_dists_all = np.hypot(def_arr[:, 0] - sx, def_arr[:, 1] - sy)
    def_dists = np.sort(def_dists_all)
    closest_d = float(def_dists[0]) if len(def_dists) >= 1 else 6.0
    second_d = float(def_dists[1]) if len(def_dists) >= 2 else closest_d + 2.0

    nearest_idx = int(np.argmin(def_dists_all))
    dx_d, dy_d = def_arr[nearest_idx, 0] - sx, def_arr[nearest_idx, 1] - sy
    hx, hy = HOOP_X_M - sx, HOOP_Y_M - sy
    h_norm = float(np.hypot(hx, hy)) + 1e-6
    d_norm = float(np.hypot(dx_d, dy_d)) + 1e-6
    cos_a = float(np.clip((dx_d * hx + dy_d * hy) / (d_norm * h_norm), -1.0, 1.0))
    contest_angle = float(np.degrees(np.arccos(cos_a)))
    corridor_pressure = float(max(0.0, cos_a) / (closest_d + 0.5))

    def_in_paint = int(np.sum((def_arr[:, 0] <= PAINT_X_MAX_M) & (np.abs(def_arr[:, 1]) <= PAINT_Y_HALF_M)))
    tm_arr = np.asarray(teammates_xy, dtype=float)
    off_in_paint = int(np.sum((tm_arr[:, 0] <= PAINT_X_MAX_M) & (np.abs(tm_arr[:, 1]) <= PAINT_Y_HALF_M))) if len(tm_arr) else 0
    nearest_tm = float(np.min(np.hypot(tm_arr[:, 0] - sx, tm_arr[:, 1] - sy))) if len(tm_arr) else 4.0

    feat_row = {
        "dist_hoop_m": dist_h,
        "angle_abs_deg": angle_abs,
        "is_three": is_3,
        "in_paint": in_paint,
        "closest_def_dist_m": closest_d,
        "second_def_dist_m": second_d,
        "def_closing_speed_mps": params["closeout_speed_mps"] if closest_d < 2.2 else params["open_closing_speed_mps"],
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
    }

    use_bundle = bundle if bundle is not None else _load_xp_bundle()
    feat_cols = use_bundle.get("features", FEATURE_COLS)
    X_cand = pd.DataFrame([feat_row])[feat_cols]
    p_make = float(predict_make_prob(use_bundle, X_cand)[0])
    return p_make * (3.0 if is_3 else 2.0)


def passing_lane_clearance(
    p_from: tuple[float, float],
    p_to: tuple[float, float],
    defenders: list[tuple[float, float]],
) -> tuple[float, float]:
    """Return ``(min_defender_dist_to_pass_segment_m, pass_feasibility_factor in [0.40, 1.0])``."""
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
    prior_k: float = 20.0,
) -> dict[str, tuple[float, int]]:
    """Lookup Empirical Bayes shrunk ΔxP and sample size per delay category for ``(screen, defense)``."""
    base = df_delayed[df_delayed["delta_xp"].notna()] if "delta_xp" in df_delayed.columns else pd.DataFrame()
    if base.empty:
        return {cat: (0.0, 0) for cat in [CAT_DIRECT, CAT_TWO_MAN_1P, CAT_DELAYED_1, CAT_DELAYED_2]}

    sub = base[
        (base["screen_subtype"] == screen_type)
        & (base["screen_coverage"] == defense_type)
    ]

    out: dict[str, tuple[float, int]] = {}
    for cat in [CAT_DIRECT, CAT_TWO_MAN_1P, CAT_DELAYED_1, CAT_DELAYED_2]:
        global_c = base[base["delay_category"] == cat]
        prior_mean = float(global_c["delta_xp"].mean()) if not global_c.empty else 0.0
        c_sub = sub[sub["delay_category"] == cat]
        n = int(len(c_sub))
        if n > 0:
            raw_mean = float(c_sub["delta_xp"].mean())
            shrunk = (n * raw_mean + prior_k * prior_mean) / (n + prior_k)
            out[cat] = (float(shrunk), n)
        else:
            out[cat] = (prior_mean, 0)
    return out


def _project_defenders_for_drive(
    def_list: list[tuple[float, float]],
    target_xy: tuple[float, float],
    drive_end_xy: tuple[float, float],
    sim_params: dict[str, float],
) -> list[tuple[float, float]]:
    """Simulate ~1 s defensive rotation during a closeout drive or roll."""
    arr = list(def_list)
    d_to_rec = [np.hypot(d[0] - target_xy[0], d[1] - target_xy[1]) for d in arr]
    prim_i = int(np.argmin(d_to_rec))
    arr[prim_i] = _move_toward(arr[prim_i], drive_end_xy, sim_params["drive_primary_trail_m"], min_stop_m=0.8)

    d_to_end = [
        (np.hypot(d[0] - drive_end_xy[0], d[1] - drive_end_xy[1]) if i != prim_i else 999.0)
        for i, d in enumerate(arr)
    ]
    help_i = int(np.argmin(d_to_end))
    arr[help_i] = _move_toward(arr[help_i], drive_end_xy, sim_params["drive_help_shift_m"], min_stop_m=0.7)
    return arr


def _project_defenders_for_2_passes(
    def_list: list[tuple[float, float]],
    target_xy: tuple[float, float],
    sim_params: dict[str, float],
) -> list[tuple[float, float]]:
    """Simulate ~1.4 s closeout rotation toward the final 2-pass shooter."""
    arr = list(def_list)
    d_to_rec = [np.hypot(d[0] - target_xy[0], d[1] - target_xy[1]) for d in arr]
    close_i = int(np.argmin(d_to_rec))
    arr[close_i] = _move_toward(arr[close_i], target_xy, sim_params["two_pass_closeout_m"], min_stop_m=0.85)
    return arr


def evaluate_tactical_choices(
    off_players: dict[str, tuple[float, float]],
    def_players: dict[str, tuple[float, float]],
    screen_type: str,
    defense_type: str,
    shot_clock: float,
    df_delayed: pd.DataFrame,
    sim_params: dict[str, float] | None = None,
    bundle: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate 0-pass, 1-pass (Roll/Pop, C&S, Pass->Drive), and 2-pass What-If options."""
    params = {**DEFAULT_SIM_PARAMS, **(sim_params or {})}
    w_prior = float(params["empirical_prior_weight"])
    def_list = list(def_players.values())
    emp = _empirical_lift_lookup(df_delayed, screen_type, defense_type, prior_k=params["eb_prior_k"])
    handler_xy = off_players["Ball Handler"]

    rows: list[dict[str, Any]] = []
    xp_by_role: dict[str, float] = {}

    # 1. 0 pass: Ball Handler direct shot
    xp_handler = _compute_xp_for_candidate(
        handler_xy,
        [xy for r, xy in off_players.items() if r != "Ball Handler"],
        def_list,
        shot_clock,
        is_catch_and_shoot=False,
        sim_params=params,
        bundle=bundle,
    )
    xp_by_role["Ball Handler"] = xp_handler
    dxp_0, n_0 = emp[CAT_DIRECT]
    direct_score = xp_handler + w_prior * dxp_0
    rows.append({
        "role": "Ball Handler",
        "action_type": "direct",
        "relay_role": None,
        "end_xy": handler_xy,
        "Option": "0 passes — Direct shot (Ball Handler)",
        "Passes": 0,
        "Spatial xP": round(xp_handler, 3),
        "Pass Feasibility": 1.00,
        "Def. Lane (m)": np.nan,
        "EB Prior ΔxP": round(dxp_0, 4),
        "Cell N": n_0,
        "What-If Score": round(direct_score, 3),
    })

    # 2. 1 pass: Screener (Roll vs Pop)
    screener_xy = off_players["Screener"]
    scr_dist_h = float(np.hypot(screener_xy[0] - HOOP_X_M, screener_xy[1] - HOOP_Y_M))
    is_roll = (screen_type == "Pick & Roll") or (scr_dist_h <= 5.0 and screen_type != "Pick & Pop")
    if is_roll:
        roll_xy = _move_toward(screener_xy, (HOOP_X_M, HOOP_Y_M), 1.6, min_stop_m=1.1)
        def_roll = _project_defenders_for_drive(def_list, screener_xy, roll_xy, params)
        xp_scr = _compute_xp_for_candidate(
            roll_xy,
            [xy for r, xy in off_players.items() if r != "Screener"],
            def_roll,
            max(2.0, shot_clock - 1.0),
            is_catch_and_shoot=False,
            sim_params=params,
            shooter_speed_mps=2.8,
            shooter_radial_vel_mps=2.2,
            shooter_lateral_speed_mps=0.8,
            bundle=bundle,
        )
        scr_label = "1 pass — Screener (Roll to rim)"
        scr_end_xy = roll_xy
        scr_action = "roll"
    else:
        xp_scr = _compute_xp_for_candidate(
            screener_xy,
            [xy for r, xy in off_players.items() if r != "Screener"],
            def_list,
            max(2.0, shot_clock - 0.8),
            is_catch_and_shoot=True,
            sim_params=params,
            bundle=bundle,
        )
        scr_label = "1 pass — Screener (Pop C&S)"
        scr_end_xy = screener_xy
        scr_action = "1p_cs"

    xp_by_role["Screener"] = xp_scr
    lane_scr, feas_scr = passing_lane_clearance(handler_xy, scr_end_xy, def_list)
    dxp_duo, n_duo = emp[CAT_TWO_MAN_1P]
    rows.append({
        "role": "Screener",
        "action_type": scr_action,
        "relay_role": None,
        "end_xy": scr_end_xy,
        "Option": scr_label,
        "Passes": 1,
        "Spatial xP": round(xp_scr, 3),
        "Pass Feasibility": round(feas_scr, 2),
        "Def. Lane (m)": round(lane_scr, 2),
        "EB Prior ΔxP": round(dxp_duo, 4),
        "Cell N": n_duo,
        "What-If Score": round(xp_scr * feas_scr + w_prior * dxp_duo, 3),
    })

    # 3. Perimeter teammates: 1 pass C&S, 1 pass -> Drive, and 2 passes (Swing)
    dxp_1p, n_1p = emp[CAT_DELAYED_1]
    dxp_2p, n_2p = emp[CAT_DELAYED_2]
    perim_roles = ["Weakside Wing", "Strongside Corner", "Weakside Corner"]

    for role in perim_roles:
        cand_xy = off_players[role]
        others = [xy for r, xy in off_players.items() if r != role]
        lane_m, feas = passing_lane_clearance(handler_xy, cand_xy, def_list)

        xp_cs = _compute_xp_for_candidate(
            cand_xy, others, def_list, max(2.0, shot_clock - 0.8),
            is_catch_and_shoot=True, sim_params=params, bundle=bundle,
        )
        xp_by_role[role] = xp_cs
        rows.append({
            "role": role,
            "action_type": "1p_cs",
            "relay_role": None,
            "end_xy": cand_xy,
            "Option": f"1 pass — {role} (C&S)",
            "Passes": 1,
            "Spatial xP": round(xp_cs, 3),
            "Pass Feasibility": round(feas, 2),
            "Def. Lane (m)": round(lane_m, 2),
            "EB Prior ΔxP": round(dxp_1p, 4),
            "Cell N": n_1p,
            "What-If Score": round(xp_cs * feas + w_prior * dxp_1p, 3),
        })

        dist_h = float(np.hypot(cand_xy[0] - HOOP_X_M, cand_xy[1] - HOOP_Y_M))
        if dist_h > 4.5:
            drive_end = _move_toward(cand_xy, (HOOP_X_M, HOOP_Y_M), 2.8, min_stop_m=1.3)
            def_drv = _project_defenders_for_drive(def_list, cand_xy, drive_end, params)
            _, drv_clear = passing_lane_clearance(cand_xy, drive_end, def_drv)
            xp_drv = _compute_xp_for_candidate(
                drive_end, others, def_drv, max(2.0, shot_clock - 1.8),
                is_catch_and_shoot=False, sim_params=params,
                shooter_speed_mps=3.4, shooter_radial_vel_mps=2.6, shooter_lateral_speed_mps=1.0,
                bundle=bundle,
            )
            eff_feas = feas * (0.55 + 0.45 * drv_clear)
            rows.append({
                "role": role,
                "action_type": "drive",
                "relay_role": None,
                "end_xy": drive_end,
                "Option": f"1 pass → Drive ({role})",
                "Passes": 1,
                "Spatial xP": round(xp_drv, 3),
                "Pass Feasibility": round(eff_feas, 2),
                "Def. Lane (m)": round(lane_m, 2),
                "EB Prior ΔxP": round(dxp_1p, 4),
                "Cell N": n_1p,
                "What-If Score": round(xp_drv * eff_feas + w_prior * dxp_1p, 3),
            })

        best_relay = None
        best_2p_feas = -1.0
        best_2p_lane = 0.0
        for relay in [r for r in OFF_ROLES if r not in ("Ball Handler", role)]:
            r_xy = off_players[relay]
            l1, f1 = passing_lane_clearance(handler_xy, r_xy, def_list)
            l2, f2 = passing_lane_clearance(r_xy, cand_xy, def_list)
            comb_f = f1 * f2
            if comb_f > best_2p_feas:
                best_2p_feas = comb_f
                best_relay = relay
                best_2p_lane = min(l1, l2)

        def_2p = _project_defenders_for_2_passes(def_list, cand_xy, params)
        xp_2p = _compute_xp_for_candidate(
            cand_xy, others, def_2p, max(2.0, shot_clock - 1.6),
            is_catch_and_shoot=True, sim_params=params, bundle=bundle,
        )
        rows.append({
            "role": role,
            "action_type": "2p",
            "relay_role": best_relay,
            "end_xy": cand_xy,
            "Option": f"2 passes — via {best_relay} → {role}",
            "Passes": 2,
            "Spatial xP": round(xp_2p, 3),
            "Pass Feasibility": round(best_2p_feas, 2),
            "Def. Lane (m)": round(best_2p_lane, 2),
            "EB Prior ΔxP": round(dxp_2p, 4),
            "Cell N": n_2p,
            "What-If Score": round(xp_2p * best_2p_feas + w_prior * dxp_2p, 3),
        })

    df_ranked = pd.DataFrame(rows).sort_values("What-If Score", ascending=False).reset_index(drop=True)
    best = df_ranked.iloc[0]
    pass_rows = df_ranked[df_ranked["Passes"] >= 1]
    best_pass_score = float(pass_rows["What-If Score"].max()) if not pass_rows.empty else 0.0

    summary: dict[str, Any] = {
        "best_role": str(best["role"]),
        "best_action_type": str(best["action_type"]),
        "best_relay": best["relay_role"],
        "best_end_xy": tuple(best["end_xy"]),
        "best_option": str(best["Option"]),
        "best_passes": int(best["Passes"]),
        "best_score": float(best["What-If Score"]),
        "best_xp": float(best["Spatial xP"]),
        "direct_score": float(direct_score),
        "best_pass_score": float(best_pass_score),
        "xp_by_role": xp_by_role,
        "delayed_2p_dxp": float(dxp_2p),
        "delayed_2p_n": int(n_2p),
        "emp_by_cat": emp,
        "sim_params": params,
    }
    return df_ranked, summary


def validate_simulator_on_real_possessions(
    df_delayed: pd.DataFrame | None = None,
    max_possessions: int = 250,
    save: bool = True,
) -> dict[str, Any]:
    """Backtest the What-If simulator on real 25 fps half-court screened possessions.

    Checks:
    1. Correlation between simulated ``xP`` at ``screen_frame`` for the eventual shooter's
       matched role and actual realized ``xP`` at shot release.
    2. Whether ``(best_pass_score - direct_score)`` predicts whether the offense actually
       passed after the screen (``n_passes_post_screen >= 1``).
    3. Mean realized ``xP`` when actual pass/shoot behavior matches vs. differs from the simulator.
    """
    if df_delayed is None:
        df_delayed = pd.read_parquet(PROCESSED_DIR / "micro" / "shots_delayed_advantage.parquet")

    cand = df_delayed[
        df_delayed["has_screen"].astype(bool)
        & df_delayed["screen_frame"].notna()
        & (df_delayed["in_half_court"].astype(bool) if "in_half_court" in df_delayed.columns else True)
    ].copy()
    if len(cand) > max_possessions:
        cand = cand.sample(n=max_possessions, random_state=42)

    bundle = _load_xp_bundle()
    # Sort by gameId so LRU tracking cache hits maximally
    cand = cand.sort_values("gameId").reset_index(drop=True)

    sim_xps: list[float] = []
    actual_xps: list[float] = []
    score_diffs: list[float] = []
    actual_passed: list[int] = []
    aligned_xps: list[float] = []
    unaligned_xps: list[float] = []

    for row in cand.itertuples(index=False):
        snap = load_possession_snapshot(
            game_id=int(row.gameId),
            screen_frame=int(row.screen_frame),
            off_team_id=int(row.offTeamId),
            screener_id=getattr(row, "screener_id", np.nan),
            beneficiary_id=getattr(row, "beneficiary_id", np.nan),
        )
        if snap is None:
            continue

        sc_val = float(row.shot_clock) if pd.notna(getattr(row, "shot_clock", np.nan)) else 12.0
        _, summary = evaluate_tactical_choices(
            off_players=snap["off"],
            def_players=snap["def"],
            screen_type=str(row.screen_subtype),
            defense_type=str(row.screen_coverage),
            shot_clock=float(np.clip(sc_val, 2.0, 24.0)),
            df_delayed=df_delayed,
            bundle=bundle,
        )

        # Map actual shooter role to simulated role xP
        role_tag = str(getattr(row, "shooter_screen_role", "beneficiary"))
        if role_tag == "beneficiary":
            sim_role_xp = summary["xp_by_role"]["Ball Handler"]
        elif role_tag == "screener":
            sim_role_xp = summary["xp_by_role"]["Screener"]
        else:
            sim_role_xp = float(np.mean([
                summary["xp_by_role"]["Weakside Wing"],
                summary["xp_by_role"]["Strongside Corner"],
                summary["xp_by_role"]["Weakside Corner"],
            ]))

        act_xp = float(row.xp)
        did_pass = int(int(getattr(row, "n_passes_post_screen", 0)) >= 1)
        sim_prefers_pass = int(summary["best_pass_score"] > summary["direct_score"])

        sim_xps.append(sim_role_xp)
        actual_xps.append(act_xp)
        score_diffs.append(float(summary["best_pass_score"] - summary["direct_score"]))
        actual_passed.append(did_pass)
        if did_pass == sim_prefers_pass:
            aligned_xps.append(act_xp)
        else:
            unaligned_xps.append(act_xp)

    n_eval = len(actual_xps)
    if n_eval < 10:
        report: dict[str, Any] = {"n_evaluated": n_eval, "status": "insufficient_samples"}
    else:
        arr_pass = np.asarray(actual_passed, dtype=int)
        arr_diff = np.asarray(score_diffs, dtype=float)
        sim_pass_mask = arr_diff > 0.0
        auc_pass = float(roc_auc_score(arr_pass, arr_diff)) if len(np.unique(arr_pass)) == 2 else None
        report = {
            "n_evaluated": int(n_eval),
            "corr_sim_vs_actual_xp": round(float(np.corrcoef(sim_xps, actual_xps)[0, 1]), 4),
            "actual_pass_rate_when_sim_says_pass": round(float(arr_pass[sim_pass_mask].mean()), 4) if sim_pass_mask.any() else None,
            "actual_pass_rate_when_sim_says_shoot": round(float(arr_pass[~sim_pass_mask].mean()), 4) if (~sim_pass_mask).any() else None,
            "pass_prediction_roc_auc": round(auc_pass, 4) if auc_pass is not None else None,
            "decision_alignment_rate": round(float(len(aligned_xps) / n_eval), 4),
            "mean_actual_xp_aligned": round(float(np.mean(aligned_xps)), 4) if aligned_xps else None,
            "mean_actual_xp_unaligned": round(float(np.mean(unaligned_xps)), 4) if unaligned_xps else None,
            "note": "Backtest checks screen-frame heuristic score against realized post-screen action; descriptive diagnostic only.",
        }

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with open(MODELS_DIR / "simulator_validation.json", "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

    print("[Simulator Validation] Backtest on real 25 fps half-court possessions:")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    validate_simulator_on_real_possessions(save=True)
