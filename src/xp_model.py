"""Module 3: Purely Situational Expected Points (xP) Model.

Strictly excludes:
- Shooter identity, team identity, and historical player shooting percentages.
- Post-action mediators (``dribbles_before``, ``release_time_s``, ``catch_and_shoot``),
  which are consequences of the screen action rather than pure release geometry.

Extracts 25 fps tracking kinematics at shot release (closing speed, contest angle,
shooter velocity, paint density, spacing) combined with FIBA court geometry and shot
clock context. Trains a 5-fold match-grouped (``GroupKFold`` by ``gameId``) 50/50
probability ensemble blending regularized LightGBM and L2 Logistic Regression—without
isotonic distortion—and benchmarks out-of-fold against a simple distance + 3pt baseline
and SkillCorner's proprietary ``shotQuality`` (0-100 scale).
"""

from __future__ import annotations

import inspect
import json
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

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

# Strictly 17 pure spatial, kinematic, and clock features at shot release.
# NO identity columns AND NO post-action mediators (dribbles_before, release_time_s, catch_and_shoot).
FEATURE_COLS: list[str] = [
    "dist_hoop_m",
    "angle_abs_deg",
    "is_three",
    "in_paint",
    "closest_def_dist_m",
    "second_def_dist_m",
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
    "is_transition",
]

MEDIATOR_COLS: tuple[str, ...] = ("dribbles_before", "release_time_s", "catch_and_shoot")
FORBIDDEN_IDENTITY_COLS: frozenset[str] = frozenset({
    "shooterId",
    "offTeamId",
    "defTeamId",
    "gameId",
    "closestDefId",
    "passerId",
    "blockerId",
    "player_name",
})


def make_logreg(
    alpha: float = 10.0,
    max_iter: int = 500,
    random_state: int = 42,
    solver: str = "lbfgs",
) -> LogisticRegression:
    """Create a scikit-learn version-safe L2 LogisticRegression without deprecation warnings.

    In scikit-learn >= 1.10, ``alpha`` replaces ``C`` (with ``alpha = 1 / C``).
    """
    sig_params = inspect.signature(LogisticRegression.__init__).parameters
    kwargs: dict[str, Any] = {"max_iter": max_iter, "random_state": random_state, "solver": solver}
    if "alpha" in sig_params:
        kwargs["alpha"] = alpha
    else:
        kwargs["C"] = 1.0 / max(alpha, 1e-9)
    return LogisticRegression(**kwargs)


def make_spatial_logreg_pipeline(alpha: float = 10.0, max_iter: int = 500, random_state: int = 42) -> Pipeline:
    """Build median-imputation + standardization + L2 logistic regression pipeline."""
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        make_logreg(alpha=alpha, max_iter=max_iter, random_state=random_state),
    )


def predict_make_prob(bundle: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Predict P(make) from a saved xP model bundle (supports ensemble and legacy bundles)."""
    feat_cols: list[str] = bundle.get("features", FEATURE_COLS)
    X_use = X[feat_cols]
    if "lgb_model" in bundle and "lr_model" in bundle:
        w = float(bundle.get("blend_weight", 0.5))
        p_lgb = bundle["lgb_model"].predict_proba(X_use)[:, 1]
        p_lr = bundle["lr_model"].predict_proba(X_use)[:, 1]
        probs = w * p_lgb + (1.0 - w) * p_lr
    else:
        p_raw = bundle["model"].predict_proba(X_use)[:, 1]
        cal = bundle.get("calibrator")
        probs = cal.predict(p_raw) if cal is not None else p_raw
    return np.clip(np.asarray(probs, dtype=float), 0.02, 0.95)


def extract_shot_tracking_features_for_game(
    shots_g: pd.DataFrame,
    df_tr: pd.DataFrame,
    hoop_xy: tuple[float, float] = (HOOP_X_M, HOOP_Y_M),
    fps: int = 25,
) -> pd.DataFrame:
    """Compute 25 fps kinematic & spatial context features at shot release for one game."""
    dt = 1.0 / float(fps)
    tr_idx_groups = {int(f): grp for f, grp in df_tr.groupby("frameIdx", sort=False)}
    hoop_x, hoop_y = float(hoop_xy[0]), float(hoop_xy[1])
    hoop = np.array([hoop_x, hoop_y], dtype=float)

    rows: list[dict[str, Any]] = []
    for s in shots_g.itertuples(index=False):
        f_rel = int(s.startFrame)
        f_pre = f_rel - 10  # -0.40s before release at 25 fps
        shooter_id = int(s.shooterId)
        off_team_id = int(s.offTeamId)

        grp_rel = tr_idx_groups.get(f_rel)
        if grp_rel is None:
            for delta in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5):
                if (f_rel + delta) in tr_idx_groups:
                    grp_rel = tr_idx_groups[f_rel + delta]
                    break

        sx = float(s.loc_x_m)
        sy = float(s.loc_y_m)
        dist_h = float(np.hypot(sx - hoop_x, sy - hoop_y))
        angle_abs = abs(float(np.degrees(np.arctan2(sy - hoop_y, sx - hoop_x))))
        three_val = getattr(s, "three", np.nan)
        is_3 = int(bool(three_val)) if pd.notna(three_val) else int(is_three_pointer_fiba(sx, sy))
        in_ra = int(dist_h <= RA_RADIUS_M)
        in_paint = int((sx <= PAINT_X_MAX_M) and (abs(sy) <= PAINT_Y_HALF_M))
        is_corner_3 = int(bool(is_3) and (sx <= THREE_PT_ARC_BREAK_X_M))

        closest_def_raw = getattr(s, "closestDefDist_m", np.nan)
        closest_d = float(closest_def_raw) if pd.notna(closest_def_raw) else np.nan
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
            off_p = players[players["teamId"] == off_team_id]
            def_p = players[players["teamId"] != off_team_id]

            sh_row = off_p[off_p["playerId"] == shooter_id]
            if not sh_row.empty and not def_p.empty:
                sh_xy = np.array([float(sh_row.iloc[0]["x_off_m"]), float(sh_row.iloc[0]["y_off_m"])])
                if np.hypot(sh_xy[0] - sx, sh_xy[1] - sy) > 3.0 and np.hypot(-sh_xy[0] - sx, -sh_xy[1] - sy) < 2.0:
                    sign_fix = -1.0
                else:
                    sign_fix = 1.0

                sh_xy = sh_xy * sign_fix
                def_xy = def_p[["x_off_m", "y_off_m"]].to_numpy(dtype=float) * sign_fix
                def_ids = def_p["playerId"].to_numpy(dtype=int)

                d_defs = np.hypot(def_xy[:, 0] - sh_xy[0], def_xy[:, 1] - sh_xy[1])
                order = np.argsort(d_defs)
                closest_d = float(d_defs[order[0]])
                closest_def_id = int(def_ids[order[0]])
                second_d = float(d_defs[order[1]]) if len(order) > 1 else closest_d
                n_def_2m = int(np.sum(d_defs <= 2.0))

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

                def_paint = int(np.sum((def_xy[:, 0] <= PAINT_X_MAX_M) & (np.abs(def_xy[:, 1]) <= PAINT_Y_HALF_M)))
                tm_p = off_p[off_p["playerId"] != shooter_id]
                if not tm_p.empty:
                    tm_xy = tm_p[["x_off_m", "y_off_m"]].to_numpy(dtype=float) * sign_fix
                    off_paint = int(np.sum((tm_xy[:, 0] <= PAINT_X_MAX_M) & (np.abs(tm_xy[:, 1]) <= PAINT_Y_HALF_M)))
                    nearest_tm_d = float(np.min(np.hypot(tm_xy[:, 0] - sh_xy[0], tm_xy[:, 1] - sh_xy[1])))

                grp_pre = None
                dt_window = 10 * dt
                for d_f in (0, 1, -1, 2, -2):
                    if (f_pre + d_f) in tr_idx_groups:
                        grp_pre = tr_idx_groups[f_pre + d_f]
                        dt_window = max((f_rel - (f_pre + d_f)) * dt, 0.12)
                        break
                if grp_pre is not None:
                    sh_pre_row = grp_pre[grp_pre["playerId"] == shooter_id]
                    def_pre_row = grp_pre[grp_pre["playerId"] == closest_def_id]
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

        sc_raw = getattr(s, "shotClock", np.nan)
        sc_val = float(sc_raw) if pd.notna(sc_raw) else np.nan
        trans_raw = getattr(s, "transition", np.nan)
        rows.append({
            "shot_id": str(s.id),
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
            "is_transition": int(bool(trans_raw)) if pd.notna(trans_raw) else 0,
        })

    return pd.DataFrame(rows)


def _extract_shot_tracking_features_for_game(
    game_id: int,
    shots_g: pd.DataFrame,
    df_tr: pd.DataFrame,
) -> pd.DataFrame:
    """Backward-compatible wrapper around :func:`extract_shot_tracking_features_for_game`."""
    del game_id
    return extract_shot_tracking_features_for_game(shots_g=shots_g, df_tr=df_tr)


def build_shot_feature_table() -> pd.DataFrame:
    """Build complete situational shot dataset across all 10 games."""
    micro_dir = PROCESSED_DIR / "micro"
    shots = pd.read_parquet(micro_dir / "shots.parquet")
    valid_shots = shots.dropna(subset=["loc_x_m", "loc_y_m"]).copy().reset_index(drop=True)

    feat_parts: list[pd.DataFrame] = []
    for gid, shots_g in valid_shots.groupby("gameId", sort=True):
        df_tr = pd.read_parquet(PROCESSED_DIR / "tracking" / f"{int(gid)}.parquet")
        feat_parts.append(extract_shot_tracking_features_for_game(shots_g=shots_g, df_tr=df_tr))

    df_feats = pd.concat(feat_parts, ignore_index=True)
    merged = valid_shots.merge(df_feats, left_on="id", right_on="shot_id", how="inner")
    assert len(merged) == len(valid_shots), "Shot feature merge lost rows!"
    return merged


def train_xp_model(df_shots: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train match-grouped 50/50 LightGBM + L2 LogReg xP ensemble and benchmark vs baselines."""
    if df_shots is None:
        df_shots = build_shot_feature_table()

    # Guardrail: no shooter/team identity AND no post-action mediators
    assert not (set(FEATURE_COLS) & FORBIDDEN_IDENTITY_COLS), "Identity columns leaked into FEATURE_COLS!"
    assert not (set(FEATURE_COLS) & set(MEDIATOR_COLS)), "Post-action mediators leaked into FEATURE_COLS!"

    # Train on official FIBA FGA (exclude missed shots where shooter was fouled)
    train_mask = (~df_shots["fouled"].fillna(False).astype(bool)) | df_shots["outcome"].fillna(False).astype(bool)
    df_train = df_shots[train_mask].copy().reset_index(drop=True)

    X_train = df_train[FEATURE_COLS]
    X_base = df_train[["dist_hoop_m", "is_three"]]
    y_train = df_train["outcome"].astype(int).to_numpy()
    groups = df_train["gameId"].astype(int).to_numpy()

    gkf = GroupKFold(n_splits=5)
    oof_base = np.zeros(len(df_train), dtype=float)
    oof_lgb = np.zeros(len(df_train), dtype=float)
    oof_lr = np.zeros(len(df_train), dtype=float)
    fold_lgb_models: list[lgb.LGBMClassifier] = []

    lgb_params: dict[str, Any] = dict(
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
        n_jobs=1,
        verbose=-1,
    )

    for tr_idx, va_idx in gkf.split(X_train, y_train, groups):
        # 1. Simple distance + 3pt baseline
        base_m = make_spatial_logreg_pipeline(alpha=1.0, max_iter=500, random_state=42)
        base_m.fit(X_base.iloc[tr_idx], y_train[tr_idx])
        oof_base[va_idx] = base_m.predict_proba(X_base.iloc[va_idx])[:, 1]

        # 2. Pure spatial LightGBM
        m_lgb = lgb.LGBMClassifier(**lgb_params)
        m_lgb.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        oof_lgb[va_idx] = m_lgb.predict_proba(X_train.iloc[va_idx])[:, 1]
        fold_lgb_models.append(m_lgb)

        # 3. Pure spatial L2 Logistic Regression
        m_lr = make_spatial_logreg_pipeline(alpha=10.0, max_iter=500, random_state=42)
        m_lr.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        oof_lr[va_idx] = m_lr.predict_proba(X_train.iloc[va_idx])[:, 1]

    blend_weight = 0.5
    oof_ens = np.clip(blend_weight * oof_lgb + (1.0 - blend_weight) * oof_lr, 0.02, 0.95)

    # Fit final ensemble on all FGA training rows for inference on held-out fouled misses & simulator
    final_lgb = lgb.LGBMClassifier(**lgb_params)
    final_lgb.fit(X_train, y_train)
    final_lr = make_spatial_logreg_pipeline(alpha=10.0, max_iter=500, random_state=42)
    final_lr.fit(X_train, y_train)

    bundle: dict[str, Any] = {
        "model": final_lgb,
        "lgb_model": final_lgb,
        "lr_model": final_lr,
        "blend_weight": blend_weight,
        "calibrator": None,
        "features": FEATURE_COLS,
    }

    # Strictly OOF evaluation metrics
    def _eval_probs(probs: np.ndarray) -> dict[str, float]:
        return {
            "roc_auc": round(float(roc_auc_score(y_train, probs)), 4),
            "brier": round(float(brier_score_loss(y_train, probs)), 4),
            "logloss": round(float(log_loss(y_train, np.clip(probs, 1e-6, 1.0 - 1e-6))), 4),
        }

    base_metrics = _eval_probs(oof_base)
    lgb_metrics = _eval_probs(oof_lgb)
    lr_metrics = _eval_probs(oof_lr)
    ens_metrics = _eval_probs(oof_ens)

    # Score all shots (strictly OOF predictions for training rows to avoid in-sample optimism)
    df_scored = df_shots.copy()
    all_p = predict_make_prob(bundle, df_scored[FEATURE_COLS])
    df_scored["p_make_pred"] = all_p
    df_scored.loc[train_mask, "p_make_pred"] = oof_ens
    df_scored["xp"] = df_scored["shot_value"].astype(float) * df_scored["p_make_pred"]
    df_scored["xp_residual"] = df_scored["points_scored"].astype(float) - df_scored["xp"]

    # SkillCorner shotQuality reference (stored on 0-100 percentage scale -> divide by 100)
    sc_mask = df_train["shotQuality"].notna().to_numpy()
    sc_ref: dict[str, Any] = {"n": int(sc_mask.sum()), "roc_auc": None, "brier": None, "corr_with_ensemble": None}
    corr_sq = float("nan")
    if sc_mask.sum() > 10:
        sc_p = np.clip(df_train.loc[sc_mask, "shotQuality"].to_numpy(dtype=float) / 100.0, 1e-6, 1.0 - 1e-6)
        corr_sq = float(np.corrcoef(oof_ens[sc_mask], sc_p)[0, 1])
        sc_ref = {
            "n": int(sc_mask.sum()),
            "roc_auc": round(float(roc_auc_score(y_train[sc_mask], sc_p)), 4),
            "brier": round(float(brier_score_loss(y_train[sc_mask], sc_p)), 4),
            "corr_with_ensemble": round(corr_sq, 4),
        }

    # Feature importances (mean across LightGBM CV folds)
    importances = np.mean([m.feature_importances_ for m in fold_lgb_models], axis=0)
    feat_imp = {f: round(float(v), 2) for f, v in sorted(zip(FEATURE_COLS, importances), key=lambda x: -x[1])}

    # Sanity checks
    mean_p_2 = float(df_scored[df_scored["shot_value"] == 2]["p_make_pred"].mean())
    mean_p_3 = float(df_scored[df_scored["shot_value"] == 3]["p_make_pred"].mean())
    mean_xp_open = float(df_scored[df_scored["contestLevel"] == "open"]["xp"].mean())
    mean_xp_tight = float(df_scored[df_scored["contestLevel"] == "plus"]["xp"].mean())
    assert mean_p_2 > mean_p_3, f"Expected P(make|2pt) > P(make|3pt), got {mean_p_2} vs {mean_p_3}"
    assert mean_xp_open > mean_xp_tight, f"Expected xP(open) > xP(plus), got {mean_xp_open} vs {mean_xp_tight}"

    metrics: dict[str, Any] = {
        "n_shots_total": int(len(df_scored)),
        "n_shots_train_fga": int(len(df_train)),
        "n_features": int(len(FEATURE_COLS)),
        "features": FEATURE_COLS,
        "excluded_mediators": list(MEDIATOR_COLS),
        "calibration_method": "none (naturally calibrated 50/50 LGBM+LogReg ensemble)",
        "oof_roc_auc": ens_metrics["roc_auc"],
        "oof_brier": ens_metrics["brier"],
        "oof_logloss": ens_metrics["logloss"],
        "baseline_dist_3pt": base_metrics,
        "lgbm_only": lgb_metrics,
        "logreg_only": lr_metrics,
        "skillcorner_sq_reference": sc_ref,
        "actual_make_rate_fga": round(float(y_train.mean()), 4),
        "mean_oof_p_make_fga": round(float(oof_ens.mean()), 4),
        "mean_p_make_2pt": round(mean_p_2, 4),
        "mean_p_make_3pt": round(mean_p_3, 4),
        "mean_xp_open": round(mean_xp_open, 4),
        "mean_xp_contested_plus": round(mean_xp_tight, 4),
        "corr_with_skillcorner_shotQuality": round(corr_sq, 4) if np.isfinite(corr_sq) else None,
        "feature_importances": feat_imp,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODELS_DIR / "xp_lgbm.joblib")
    df_scored.to_parquet(PROCESSED_DIR / "micro" / "shots_with_xp.parquet", index=False)
    with open(MODELS_DIR / "xp_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print("[Module 3] Pure Spatial xP Ensemble Evaluation (5-fold GroupKFold by gameId):")
    print(json.dumps(metrics, indent=2))
    return df_scored, metrics


if __name__ == "__main__":
    train_xp_model()
