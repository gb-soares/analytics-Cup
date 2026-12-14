"""Module 3: Purely Situational Expected Points (xP / qSQ) Model.

Strictly excludes shooter identity, team identity, and historical player shooting percentages.
Extracts 25fps tracking kinematics at shot release (closing speed, contest angle, shooter velocity,
paint density, spacing) combined with FIBA court geometry and shot clock context.
Trains a GroupKFold (by gameId) LightGBM classifier to predict P(make), calibrated to xP = V * P(make).
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from src.config import (
    DT,
    HOOP_X_M,
    HOOP_Y_M,
    MODELS_DIR,
    PAINT_X_MAX_M,
    PAINT_Y_HALF_M,
    PROCESSED_DIR,
    RA_RADIUS_M,
    THREE_PT_ARC_BREAK_X_M,
    is_three_pointer_fiba,
)

# Strictly situational features — NO shooterId, teamId, player averages, or gameId
FEATURE_COLS: list[str] = [
    "dist_hoop_m",
    "angle_abs_deg",
    "is_three",
    "in_ra",
    "in_paint",
    "is_corner_3",
    "closest_def_dist_m",
    "second_def_dist_m",
    "n_def_within_2m",
    "def_closing_speed_mps",
    "contest_angle_deg",
    "contest_corridor_pressure",
    "shooter_speed_mps",
    "shooter_radial_vel_mps",
    "shooter_lateral_speed_mps",
    "def_in_paint_count",
    "off_in_paint_count",
    "nearest_teammate_dist_m",
    "shot_clock",
    "is_late_clock",
    "is_transition",
    "dribbles_before",
    "release_time_s",
    "catch_and_shoot",
]


def _extract_shot_tracking_features_for_game(
    game_id: int,
    shots_g: pd.DataFrame,
    df_tr: pd.DataFrame,
) -> pd.DataFrame:
    """Compute 25fps kinematic & spatial context features at shot release for one game."""
    tr_idx_groups = {int(f): grp for f, grp in df_tr.groupby("frameIdx", sort=False)}
    hoop = np.array([HOOP_X_M, HOOP_Y_M], dtype=float)

    rows: list[dict[str, Any]] = []
    for idx, s in shots_g.iterrows():
        f_rel = int(s["startFrame"])
        f_pre = f_rel - 10  # -0.40s before release
        shooter_id = int(s["shooterId"])
        off_team_id = int(s["offTeamId"])

        grp_rel = tr_idx_groups.get(f_rel)
        if grp_rel is None:
            # Find nearest active frame within +/- 5 frames
            for delta in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5):
                if (f_rel + delta) in tr_idx_groups:
                    grp_rel = tr_idx_groups[f_rel + delta]
                    break

        sx = float(s["loc_x_m"])
        sy = float(s["loc_y_m"])
        dist_h = float(np.hypot(sx - HOOP_X_M, sy - HOOP_Y_M))
        angle_abs = abs(float(np.degrees(np.arctan2(sy - HOOP_Y_M, sx - HOOP_X_M))))
        is_3 = int(bool(s["three"])) if pd.notna(s["three"]) else int(is_three_pointer_fiba(sx, sy))
        in_ra = int(dist_h <= RA_RADIUS_M)
        in_paint = int((sx <= PAINT_X_MAX_M) and (abs(sy) <= PAINT_Y_HALF_M))
        is_corner_3 = int(bool(is_3) and (sx <= THREE_PT_ARC_BREAK_X_M))

        # Default kinematic values if tracking frame missing
        closest_d = float(s["closestDefDist_m"]) if pd.notna(s.get("closestDefDist_m")) else np.nan
        second_d = np.nan
        n_def_2m = np.nan
        closing_spd = 0.0
        contest_angle = 45.0
        corridor_pressure = 0.0
        sh_spd = 0.0
        sh_rad_vel = 0.0
        sh_lat_spd = 0.0
        def_paint = np.nan
        off_paint = np.nan
        nearest_tm_d = np.nan

        if grp_rel is not None:
            players = grp_rel[grp_rel["entity_type"] != "ball"]
            # Ensure sign matches offensive hoop at (-12.4206, 0)
            off_p = players[players["teamId"] == off_team_id]
            def_p = players[players["teamId"] != off_team_id]

            sh_row = off_p[off_p["playerId"] == shooter_id]
            if not sh_row.empty and not def_p.empty:
                sh_xy = np.array([float(sh_row.iloc[0]["x_off_m"]), float(sh_row.iloc[0]["y_off_m"])])
                # Check if tracking orientation matches event loc_x_m (fallback if frame lacked chanceId)
                if np.hypot(sh_xy[0] - sx, sh_xy[1] - sy) > 3.0 and np.hypot(-sh_xy[0] - sx, -sh_xy[1] - sy) < 2.0:
                    sign_fix = -1.0
                else:
                    sign_fix = 1.0

                sh_xy = sh_xy * sign_fix
                def_xy = def_p[["x_off_m", "y_off_m"]].to_numpy(dtype=float) * sign_fix
                def_ids = def_p["playerId"].to_numpy(dtype=int)

                # Distances to defenders
                d_defs = np.hypot(def_xy[:, 0] - sh_xy[0], def_xy[:, 1] - sh_xy[1])
                order = np.argsort(d_defs)
                closest_d = float(d_defs[order[0]])
                closest_def_id = int(def_ids[order[0]])
                second_d = float(d_defs[order[1]]) if len(order) > 1 else closest_d
                n_def_2m = int(np.sum(d_defs <= 2.0))

                # Contest angle between vector (shooter->hoop) and vector (shooter->closest_def)
                v_hoop = hoop - sh_xy
                v_def = def_xy[order[0]] - sh_xy
                norm_h = float(np.linalg.norm(v_hoop))
                norm_d = float(np.linalg.norm(v_def))
                if norm_h > 1e-4 and norm_d > 1e-4:
                    cos_ang = float(np.clip(np.dot(v_hoop, v_def) / (norm_h * norm_d), -1.0, 1.0))
                    contest_angle = float(np.degrees(np.arccos(cos_ang)))
                    corridor_pressure = max(0.0, cos_ang) / (0.5 + closest_d)
                else:
                    contest_angle = 0.0
                    corridor_pressure = 1.0 / (0.5 + closest_d)

                # Paint density (excluding shooter from off_paint)
                def_paint = int(np.sum((def_xy[:, 0] <= PAINT_X_MAX_M) & (np.abs(def_xy[:, 1]) <= PAINT_Y_HALF_M)))
                tm_p = off_p[off_p["playerId"] != shooter_id]
                if not tm_p.empty:
                    tm_xy = tm_p[["x_off_m", "y_off_m"]].to_numpy(dtype=float) * sign_fix
                    off_paint = int(np.sum((tm_xy[:, 0] <= PAINT_X_MAX_M) & (np.abs(tm_xy[:, 1]) <= PAINT_Y_HALF_M)))
                    nearest_tm_d = float(np.min(np.hypot(tm_xy[:, 0] - sh_xy[0], tm_xy[:, 1] - sh_xy[1])))

                # Shooter & defender velocity over [f_rel - 10, f_rel] (0.40s)
                grp_pre = None
                for d_f in (0, 1, -1, 2, -2):
                    if (f_pre + d_f) in tr_idx_groups:
                        grp_pre = tr_idx_groups[f_pre + d_f]
                        dt_window = max((f_rel - (f_pre + d_f)) * DT, 0.12)
                        break
                if grp_pre is not None:
                    sh_pre_row = grp_pre[(grp_pre["playerId"] == shooter_id)]
                    def_pre_row = grp_pre[(grp_pre["playerId"] == closest_def_id)]
                    if not sh_pre_row.empty:
                        sh_pre_xy = np.array([
                            float(sh_pre_row.iloc[0]["x_off_m"]),
                            float(sh_pre_row.iloc[0]["y_off_m"]),
                        ]) * sign_fix
                        sh_vel = (sh_xy - sh_pre_xy) / dt_window
                        sh_spd = float(np.linalg.norm(sh_vel))
                        if norm_h > 1e-4:
                            u_hoop = v_hoop / norm_h
                            sh_rad_vel = float(np.dot(sh_vel, u_hoop))
                            sh_lat_spd = float(np.sqrt(max(0.0, sh_spd**2 - sh_rad_vel**2)))
                    if not def_pre_row.empty and not sh_pre_row.empty:
                        def_pre_xy = np.array([
                            float(def_pre_row.iloc[0]["x_off_m"]),
                            float(def_pre_row.iloc[0]["y_off_m"]),
                        ]) * sign_fix
                        d_pre = float(np.linalg.norm(def_pre_xy - sh_pre_xy))
                        closing_spd = (d_pre - closest_d) / dt_window

        sc_val = float(s["shotClock"]) if pd.notna(s.get("shotClock")) else np.nan
        rows.append({
            "shot_id": str(s["id"]),
            "dist_hoop_m": dist_h,
            "angle_abs_deg": angle_abs,
            "is_three": is_3,
            "in_ra": in_ra,
            "in_paint": in_paint,
            "is_corner_3": is_corner_3,
            "closest_def_dist_m": closest_d,
            "second_def_dist_m": second_d,
            "n_def_within_2m": n_def_2m,
            "def_closing_speed_mps": closing_spd,
            "contest_angle_deg": contest_angle,
            "contest_corridor_pressure": corridor_pressure,
            "shooter_speed_mps": sh_spd,
            "shooter_radial_vel_mps": sh_rad_vel,
            "shooter_lateral_speed_mps": sh_lat_spd,
            "def_in_paint_count": def_paint,
            "off_in_paint_count": off_paint,
            "nearest_teammate_dist_m": nearest_tm_d,
            "shot_clock": sc_val,
            "is_late_clock": int(sc_val <= 4.0) if pd.notna(sc_val) else 0,
            "is_transition": int(bool(s["transition"])) if pd.notna(s.get("transition")) else 0,
            "dribbles_before": float(s["dribblesBefore"]) if pd.notna(s.get("dribblesBefore")) else 0.0,
            "release_time_s": float(s["releaseTime"]) if pd.notna(s.get("releaseTime")) else np.nan,
            "catch_and_shoot": int(bool(s["catchAndShoot"])) if pd.notna(s.get("catchAndShoot")) else 0,
        })

    return pd.DataFrame(rows)


def build_shot_feature_table() -> pd.DataFrame:
    """Build complete situational shot dataset across all 10 games."""
    micro_dir = PROCESSED_DIR / "micro"
    shots = pd.read_parquet(micro_dir / "shots.parquet")
    valid_shots = shots.dropna(subset=["loc_x_m", "loc_y_m"]).copy().reset_index(drop=True)

    feat_parts: list[pd.DataFrame] = []
    for gid, shots_g in valid_shots.groupby("gameId", sort=True):
        df_tr = pd.read_parquet(PROCESSED_DIR / "tracking" / f"{int(gid)}.parquet")
        feat_parts.append(_extract_shot_tracking_features_for_game(int(gid), shots_g, df_tr))

    df_feats = pd.concat(feat_parts, ignore_index=True)
    merged = valid_shots.merge(df_feats, left_on="id", right_on="shot_id", how="inner")
    assert len(merged) == len(valid_shots), "Shot feature merge lost rows!"
    return merged


def train_xp_model(df_shots: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train GroupKFold LightGBM xP model without shooter identity and return scored shots + metrics."""
    if df_shots is None:
        df_shots = build_shot_feature_table()

    # Assert strict no-identity constraint
    forbidden = {"shooterId", "offTeamId", "defTeamId", "gameId", "closestDefId", "passerId", "blockerId"}
    assert not (set(FEATURE_COLS) & forbidden), "Identity columns leaked into FEATURE_COLS!"

    # Train on official FGA (exclude fouled misses, which are free-throw trips rather than FGA)
    train_mask = (~df_shots["fouled"].astype(bool)) | df_shots["outcome"].astype(bool)
    df_train = df_shots[train_mask].copy().reset_index(drop=True)

    X_train = df_train[FEATURE_COLS]
    y_train = df_train["outcome"].astype(int).to_numpy()
    groups = df_train["gameId"].astype(int).to_numpy()

    gkf = GroupKFold(n_splits=5)
    oof_raw = np.zeros(len(df_train), dtype=float)
    fold_models: list[lgb.LGBMClassifier] = []

    lgb_params = dict(
        n_estimators=180,
        learning_rate=0.03,
        num_leaves=11,
        max_depth=4,
        min_child_samples=35,
        subsample=0.8,
        colsample_bytree=0.85,
        reg_alpha=1.0,
        reg_lambda=3.0,
        random_state=42,
        verbose=-1,
    )

    for tr_idx, va_idx in gkf.split(X_train, y_train, groups):
        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        oof_raw[va_idx] = model.predict_proba(X_train.iloc[va_idx])[:, 1]
        fold_models.append(model)

    # Calibrate probabilities via out-of-fold Isotonic Regression (cross-validated to avoid bias)
    oof_cal = np.zeros(len(df_train), dtype=float)
    for tr_idx, va_idx in gkf.split(X_train, y_train, groups):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.02, y_max=0.95)
        iso.fit(oof_raw[tr_idx], y_train[tr_idx])
        oof_cal[va_idx] = iso.predict(oof_raw[va_idx])

    # Fit final full model & calibrator for inference on any shot (including fouled misses)
    final_model = lgb.LGBMClassifier(**lgb_params)
    final_model.fit(X_train, y_train)
    final_iso = IsotonicRegression(out_of_bounds="clip", y_min=0.02, y_max=0.95)
    final_iso.fit(oof_raw, y_train)

    # Metrics on strictly out-of-fold predictions
    brier_raw = float(brier_score_loss(y_train, oof_raw))
    brier_cal = float(brier_score_loss(y_train, oof_cal))
    ll_raw = float(log_loss(y_train, oof_raw))
    ll_cal = float(log_loss(y_train, oof_cal))
    auc = float(roc_auc_score(y_train, oof_cal))

    # Score all shots (use OOF calibrated prediction for training shots, final model for held-out fouled misses)
    X_all = df_shots[FEATURE_COLS]
    all_raw = final_model.predict_proba(X_all)[:, 1]
    all_cal = final_iso.predict(all_raw)
    df_shots = df_shots.copy()
    df_shots["p_make_pred"] = all_cal
    # Overwrite training rows with strictly OOF predictions to prevent in-sample optimism in Module 4
    df_shots.loc[train_mask, "p_make_pred"] = oof_cal
    df_shots["xp"] = df_shots["shot_value"].astype(float) * df_shots["p_make_pred"]
    df_shots["xp_residual"] = df_shots["points_scored"].astype(float) - df_shots["xp"]

    # Feature importances (mean across CV folds)
    importances = np.mean([m.feature_importances_ for m in fold_models], axis=0)
    feat_imp = {f: round(float(v), 2) for f, v in sorted(zip(FEATURE_COLS, importances), key=lambda x: -x[1])}

    # Compare against SkillCorner's proprietary shotQuality (when available)
    sc_valid = df_shots.dropna(subset=["shotQuality"])
    corr_sq = float(df_shots["p_make_pred"].corr(df_shots["shotQuality"])) if len(sc_valid) > 10 else np.nan

    # Sanity check: 2pt vs 3pt mean P(make) & xP
    mean_p_2 = float(df_shots[df_shots["shot_value"] == 2]["p_make_pred"].mean())
    mean_p_3 = float(df_shots[df_shots["shot_value"] == 3]["p_make_pred"].mean())
    mean_xp_open = float(df_shots[df_shots["contestLevel"] == "open"]["xp"].mean())
    mean_xp_tight = float(df_shots[df_shots["contestLevel"] == "plus"]["xp"].mean())
    assert mean_p_2 > mean_p_3, f"Expected P(make|2pt) > P(make|3pt), got {mean_p_2} vs {mean_p_3}"
    assert mean_xp_open > mean_xp_tight, f"Expected xP(open) > xP(plus), got {mean_xp_open} vs {mean_xp_tight}"

    metrics = {
        "n_shots_total": int(len(df_shots)),
        "n_shots_train_fga": int(len(df_train)),
        "oof_roc_auc": round(auc, 4),
        "oof_brier_raw": round(brier_raw, 4),
        "oof_brier_calibrated": round(brier_cal, 4),
        "oof_logloss_raw": round(ll_raw, 4),
        "oof_logloss_calibrated": round(ll_cal, 4),
        "actual_make_rate_fga": round(float(y_train.mean()), 4),
        "mean_oof_p_make_fga": round(float(oof_cal.mean()), 4),
        "mean_p_make_2pt": round(mean_p_2, 4),
        "mean_p_make_3pt": round(mean_p_3, 4),
        "mean_xp_open": round(mean_xp_open, 4),
        "mean_xp_contested_plus": round(mean_xp_tight, 4),
        "corr_with_skillcorner_shotQuality": round(corr_sq, 4),
        "feature_importances": feat_imp,
    }

    # Save artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_model, "calibrator": final_iso, "features": FEATURE_COLS}, MODELS_DIR / "xp_lgbm.joblib")
    df_shots.to_parquet(PROCESSED_DIR / "micro" / "shots_with_xp.parquet", index=False)
    with open(MODELS_DIR / "xp_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print("[Module 3] xP Model Evaluation (5-fold GroupKFold by gameId):")
    print(json.dumps(metrics, indent=2))
    return df_shots, metrics


if __name__ == "__main__":
    train_xp_model()
