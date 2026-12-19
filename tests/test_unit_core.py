"""Unit tests for the path-agnostic `screen_xp` package & tactical simulator (NO data/processed/ needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screen_xp import (
    detect_screens,
    estimate_comparative_lift,
    extract_shot_features,
    fit_xp_model,
    predict_xp,
)
from src.config import HOOP_X_M, HOOP_Y_M, classify_fiba_zone, is_three_pointer_fiba
from src.delayed_advantage import compute_wilson_ci
from src.tactical_decision import (
    OFF_ROLES,
    PRESETS,
    _compute_xp_for_candidate,
    _move_toward,
    evaluate_tactical_choices,
    load_possession_snapshot,
    passing_lane_clearance,
)


def _make_synthetic_tracking(frame_idx: int = 100) -> pd.DataFrame:
    """Create a minimal 11-entity FIBA tracking frame with `entity_type` (NO `is_ball` column)."""
    rows = []
    # 5 offensive players (teamId=1)
    off_coords = [(-6.5, 0.5), (-7.2, 1.5), (-7.0, -4.5), (-12.5, 6.8), (-12.5, -6.8)]
    for i, (x, y) in enumerate(off_coords):
        rows.append({
            "frameIdx": frame_idx,
            "entity_type": "home",
            "teamId": 1,
            "playerId": 100 + i,
            "x_m": x,
            "y_m": y,
            "x_off_m": x,
            "y_off_m": y,
            "z_m": 0.0,
            "shotClock": 14.0,
            "gameClock": 300.0,
            "chanceId": "c1",
            "offTeamId": 1,
        })
    # 5 defensive players (teamId=2)
    def_coords = [(-7.4, 0.6), (-8.8, 1.3), (-8.2, -3.5), (-12.0, 5.2), (-11.6, -4.5)]
    for i, (x, y) in enumerate(def_coords):
        rows.append({
            "frameIdx": frame_idx,
            "entity_type": "away",
            "teamId": 2,
            "playerId": 200 + i,
            "x_m": x,
            "y_m": y,
            "x_off_m": x,
            "y_off_m": y,
            "z_m": 0.0,
            "shotClock": 14.0,
            "gameClock": 300.0,
            "chanceId": "c1",
            "offTeamId": 1,
        })
    # Ball entity
    rows.append({
        "frameIdx": frame_idx,
        "entity_type": "ball",
        "teamId": -1,
        "playerId": -1,
        "x_m": -6.5,
        "y_m": 0.5,
        "x_off_m": -6.5,
        "y_off_m": 0.5,
        "z_m": 1.1,
        "shotClock": 14.0,
        "gameClock": 300.0,
        "chanceId": "c1",
        "offTeamId": 1,
    })
    return pd.DataFrame(rows)


def test_fiba_geometry_helpers() -> None:
    assert is_three_pointer_fiba(HOOP_X_M + 1.0, 0.0) is False
    assert is_three_pointer_fiba(HOOP_X_M + 7.2, 0.0) is True
    # Corner 3 (6.60 m from centerline at baseline)
    assert is_three_pointer_fiba(-12.6, 6.75) is True
    assert is_three_pointer_fiba(-12.6, 6.00) is False

    assert classify_fiba_zone(HOOP_X_M + 0.5, 0.0) == "restricted_area"
    assert classify_fiba_zone(-10.0, 0.0) == "paint_non_ra"
    assert classify_fiba_zone(-12.5, 6.9) == "corner_3_left"
    assert classify_fiba_zone(-12.5, -6.9) == "corner_3_right"
    assert classify_fiba_zone(-5.0, 0.0) == "top_3"


def test_wilson_ci_bounds() -> None:
    lo, hi = compute_wilson_ci(8, 31)
    assert 0.0 < lo < 8 / 31 < hi < 1.0
    assert compute_wilson_ci(0, 0) == (0.0, 0.0)


def test_load_possession_snapshot_uses_entity_type_not_is_ball() -> None:
    df_tr = _make_synthetic_tracking(frame_idx=250)
    assert "is_ball" not in df_tr.columns
    snap = load_possession_snapshot(
        game_id=999999,
        screen_frame=250,
        off_team_id=1,
        screener_id=101,
        beneficiary_id=100,
        tracking_df=df_tr,
    )
    assert snap is not None
    assert set(snap["off"].keys()) == set(OFF_ROLES)
    assert len(snap["def"]) == 5
    # Ball handler should match player 100
    assert snap["off"]["Ball Handler"] == (-6.5, 0.5)
    assert snap["off"]["Screener"] == (-7.2, 1.5)


def test_simulator_helpers_and_ranking_synthetic() -> None:
    assert _move_toward((0.0, 0.0), (10.0, 0.0), 3.0) == (3.0, 0.0)
    assert _move_toward((0.0, 0.0), (1.0, 0.0), 3.0, min_stop_m=0.8) == (0.2, 0.0)
    min_d, feas = passing_lane_clearance((0.0, 0.0), (4.0, 0.0), [(2.0, 0.0)])
    assert min_d == pytest.approx(0.0)
    assert 0.40 <= feas <= 1.0

    # Fit a tiny synthetic xP bundle via screen_xp and evaluate tactical options
    rng = np.random.default_rng(0)
    n = 120
    df_syn = pd.DataFrame({
        "dist_hoop_m": rng.uniform(0.5, 8.5, n),
        "angle_abs_deg": rng.uniform(0, 90, n),
        "is_three": rng.integers(0, 2, n),
        "in_paint": rng.integers(0, 2, n),
        "closest_def_dist_m": rng.uniform(0.3, 4.0, n),
        "second_def_dist_m": rng.uniform(1.0, 6.0, n),
        "def_closing_speed_mps": rng.normal(0.5, 1.0, n),
        "contest_angle_deg": rng.uniform(0, 90, n),
        "contest_corridor_pressure": rng.uniform(0, 1.5, n),
        "shooter_speed_mps": rng.uniform(0, 4, n),
        "shooter_radial_vel_mps": rng.normal(0, 1, n),
        "shooter_lateral_speed_mps": rng.uniform(0, 2.5, n),
        "def_in_paint_count": rng.integers(0, 4, n),
        "off_in_paint_count": rng.integers(0, 3, n),
        "nearest_teammate_dist_m": rng.uniform(1.5, 6.0, n),
        "shot_clock": rng.uniform(1.0, 24.0, n),
        "is_transition": rng.integers(0, 2, n),
        "gameId": rng.integers(1, 5, n),
    })
    df_syn["outcome"] = (rng.random(n) < 1.0 / (1.0 + np.exp(0.35 * (df_syn["dist_hoop_m"] - 4.0)))).astype(int)
    bundle, metrics = fit_xp_model(df_syn, n_splits=3)
    assert metrics["oof_roc_auc"] is not None

    preset = PRESETS["5-Out High PnR"]
    df_del_empty = pd.DataFrame(columns=["screen_subtype", "screen_coverage", "delay_category", "delta_xp"])
    ranked, summary = evaluate_tactical_choices(
        off_players=preset["off"],
        def_players=preset["def"],
        screen_type="Pick & Roll",
        defense_type="Drop/Soft",
        shot_clock=12.0,
        df_delayed=df_del_empty,
        bundle=bundle,
    )
    assert len(ranked) >= 10
    assert "What-If Score" in ranked.columns
    assert summary["best_option"] == ranked.iloc[0]["Option"]


def test_off_in_paint_count_excludes_shooter() -> None:
    captured: dict[str, pd.DataFrame] = {}

    class _CaptureModel:
        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            captured["X"] = X.copy()
            return np.tile(np.array([[0.5, 0.5]]), (len(X), 1))

    mock_bundle = {"model": _CaptureModel(), "calibrator": None, "features": [
        "dist_hoop_m", "angle_abs_deg", "is_three", "in_paint",
        "closest_def_dist_m", "second_def_dist_m", "def_closing_speed_mps",
        "contest_angle_deg", "contest_corridor_pressure",
        "shooter_speed_mps", "shooter_radial_vel_mps", "shooter_lateral_speed_mps",
        "def_in_paint_count", "off_in_paint_count", "nearest_teammate_dist_m",
        "shot_clock", "is_transition",
    ]}
    # Shooter IS inside the paint (-11.0, 0.0); 1 teammate IS in paint (-10.0, 1.0); 3 outside
    _compute_xp_for_candidate(
        shooter_xy=(-11.0, 0.0),
        teammates_xy=[(-10.0, 1.0), (-6.0, 0.0), (-12.5, 6.8), (-12.5, -6.8)],
        defenders_xy=[(-11.5, 0.0), (-10.2, 1.2), (-7.0, 0.0), (-12.0, 5.2), (-12.0, -5.2)],
        shot_clock=12.0,
        is_catch_and_shoot=False,
        bundle=mock_bundle,
    )
    assert int(captured["X"].loc[0, "in_paint"]) == 1
    assert int(captured["X"].loc[0, "off_in_paint_count"]) == 1


def test_screen_xp_public_api_synthetic() -> None:
    rng = np.random.default_rng(7)
    # 1. extract_shot_features
    tr = pd.concat([_make_synthetic_tracking(f) for f in (90, 100)], ignore_index=True)
    shots = pd.DataFrame([{
        "id": "s1",
        "startFrame": 100,
        "shooterId": 100,
        "offTeamId": 1,
        "loc_x_m": -6.5,
        "loc_y_m": 0.5,
        "three": True,
        "shotClock": 14.0,
        "transition": False,
        "closestDefDist_m": 0.9,
    }])
    feats = extract_shot_features(shots, tr)
    assert len(feats) == 1
    assert feats.loc[0, "shot_id"] == "s1"
    assert feats.loc[0, "closest_def_dist_m"] > 0.0

    # 2. detect_screens smoke test (short sequence -> returns valid DataFrame)
    chances = pd.DataFrame([{"id": "c1", "possessionId": "p1", "period": 1, "defTeamId": 2, "offTeamId": 1}])
    det = detect_screens(tr, chances, game_id=1)
    assert isinstance(det, pd.DataFrame)

    # 3. fit_xp_model rejects identity or mediator leakage
    bad_df = pd.DataFrame({"dist_hoop_m": [1, 2, 3, 4], "release_time_s": [0.5, 0.6, 0.7, 0.8], "outcome": [1, 0, 1, 0], "gameId": [1, 1, 2, 2]})
    with pytest.raises(ValueError, match="mediators"):
        fit_xp_model(bad_df, feature_cols=["dist_hoop_m", "release_time_s"])
    with pytest.raises(ValueError, match="Identity"):
        fit_xp_model(bad_df, feature_cols=["dist_hoop_m", "gameId"])

    # 4. predict_xp + estimate_comparative_lift
    n = 160
    df_c = pd.DataFrame({
        "dist_hoop_m": rng.uniform(1.0, 8.0, n),
        "angle_abs_deg": rng.uniform(0, 80, n),
        "is_three": rng.integers(0, 2, n),
        "in_paint": rng.integers(0, 2, n),
        "closest_def_dist_m": rng.uniform(0.4, 3.5, n),
        "second_def_dist_m": rng.uniform(1.0, 5.5, n),
        "def_closing_speed_mps": rng.normal(0.5, 0.8, n),
        "contest_angle_deg": rng.uniform(0, 90, n),
        "contest_corridor_pressure": rng.uniform(0, 1.2, n),
        "shooter_speed_mps": rng.uniform(0, 3.5, n),
        "shooter_radial_vel_mps": rng.normal(0, 1, n),
        "shooter_lateral_speed_mps": rng.uniform(0, 2, n),
        "def_in_paint_count": rng.integers(0, 4, n),
        "off_in_paint_count": rng.integers(0, 3, n),
        "nearest_teammate_dist_m": rng.uniform(1.5, 6.0, n),
        "shot_clock": rng.uniform(2.0, 24.0, n),
        "is_transition": rng.integers(0, 2, n),
        "shot_value": np.where(rng.random(n) > 0.5, 3, 2),
        "gameId": rng.integers(1, 7, n),
        "cov1": rng.normal(0, 1, n),
        "cov2": rng.normal(0, 1, n),
    })
    df_c["has_screen"] = (rng.random(n) > 0.45).astype(int)
    df_c["outcome"] = (rng.random(n) < 0.45).astype(int)
    bundle, _ = fit_xp_model(df_c, n_splits=3)
    df_c["xp"] = predict_xp(bundle, df_c)
    assert df_c["xp"].between(0.0, 3.0).all()

    res = estimate_comparative_lift(df_c, "has_screen", "xp", ["cov1", "cov2"], n_boot=30)
    assert "dr_att" in res and "ols_fe_att" in res and "dr_cluster_ci95" in res
