"""Path-agnostic core API for basketball screen detection, spatial xP, and comparative lift."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from src.causal_delta_xp import estimate_comparative_att
from src.config import HOOP_X_M, HOOP_Y_M
from src.screen_detector import detect_screens_in_game
from src.xp_model import (
    FEATURE_COLS as DEFAULT_XP_FEATURES,
    FORBIDDEN_IDENTITY_COLS,
    MEDIATOR_COLS,
    extract_shot_tracking_features_for_game,
    make_spatial_logreg_pipeline,
    predict_make_prob,
)


def detect_screens(
    df_tracking: pd.DataFrame,
    df_chances: pd.DataFrame,
    game_id: int = 0,
) -> pd.DataFrame:
    """Detect on-ball and off-ball screens from normalized FIBA-meter tracking DataFrames.

    Args:
        df_tracking: Tracking rows with ``frameIdx``, ``entity_type``, ``teamId``,
            ``playerId``, ``x_off_m``, ``y_off_m``, ``z_m``, ``shotClock``,
            ``gameClock``, ``chanceId``, ``offTeamId``.
        df_chances: Chance metadata with ``id``, ``possessionId``, ``period``,
            ``offTeamId``, ``defTeamId``.
        game_id: Optional integer game identifier attached to detected events.

    Returns:
        DataFrame of detected screen events with family, subtype, coverage, actors,
        FIBA coordinates, and defender separation metrics.
    """
    return detect_screens_in_game(game_id=game_id, df_tr=df_tracking, df_chances=df_chances)


def extract_shot_features(
    df_shots: pd.DataFrame,
    df_tracking: pd.DataFrame,
    hoop_xy: tuple[float, float] = (HOOP_X_M, HOOP_Y_M),
    fps: int = 25,
) -> pd.DataFrame:
    """Extract pure spatial and kinematic shot-release features from tracking data.

    No shooter IDs, team IDs, or post-action mediators are added to the feature set.

    Args:
        df_shots: Shot event table containing ``id``, ``startFrame``, ``shooterId``,
            ``offTeamId``, ``loc_x_m``, ``loc_y_m``, and optional ``three``, ``shotClock``,
            ``transition``, ``closestDefDist_m``.
        df_tracking: Normalized tracking DataFrame for the same game(s).
        hoop_xy: Offensive hoop coordinates in meters (default FIBA left hoop ``(-12.4206, 0.0)``).
        fps: Tracking frame rate in Hz.

    Returns:
        DataFrame of release-frame spatial and kinematic features keyed by ``shot_id``.
    """
    return extract_shot_tracking_features_for_game(
        shots_g=df_shots,
        df_tr=df_tracking,
        hoop_xy=hoop_xy,
        fps=fps,
    )


def fit_xp_model(
    df_shots: pd.DataFrame,
    feature_cols: list[str] | None = None,
    target_col: str = "outcome",
    group_col: str = "gameId",
    n_splits: int = 5,
    blend_weight: float = 0.5,
    random_state: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train and cross-validate a mediator-free, identity-free spatial xP ensemble.

    Blends regularized LightGBM and L2 Logistic Regression with match-grouped
    ``GroupKFold`` validation and compares out-of-fold metrics against a simple
    distance + 3pt baseline.

    Args:
        df_shots: Shot-level DataFrame containing features, binary target, and group ID.
        feature_cols: Feature column names (defaults to the 17 pure spatial features).
        target_col: Binary shot make column name.
        group_col: Grouping column for leakage-free CV (e.g., ``gameId``).
        n_splits: Number of GroupKFold splits (capped at number of unique groups).
        blend_weight: Weight assigned to the LightGBM branch in ``[0, 1]``.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple ``(bundle, metrics)`` where ``bundle`` can be passed to :func:`predict_xp`.
    """
    feats = list(feature_cols) if feature_cols is not None else list(DEFAULT_XP_FEATURES)
    if set(feats) & FORBIDDEN_IDENTITY_COLS:
        raise ValueError(f"Identity columns leaked into features: {set(feats) & FORBIDDEN_IDENTITY_COLS}")
    if set(feats) & set(MEDIATOR_COLS):
        raise ValueError(f"Post-action mediators leaked into features: {set(feats) & set(MEDIATOR_COLS)}")

    X = df_shots[feats]
    y = df_shots[target_col].astype(int).to_numpy()
    groups = df_shots[group_col].to_numpy()
    n_groups = len(np.unique(groups))
    eff_splits = max(2, min(n_splits, n_groups))

    lgb_params: dict[str, Any] = dict(
        n_estimators=120,
        learning_rate=0.04,
        num_leaves=11,
        max_depth=4,
        min_child_samples=max(5, min(35, len(df_shots) // 10)),
        subsample=0.8,
        colsample_bytree=0.85,
        reg_alpha=1.0,
        reg_lambda=3.0,
        random_state=random_state,
        n_jobs=1,
        verbose=-1,
    )

    gkf = GroupKFold(n_splits=eff_splits)
    oof_lgb = np.zeros(len(df_shots), dtype=float)
    oof_lr = np.zeros(len(df_shots), dtype=float)
    oof_base = np.zeros(len(df_shots), dtype=float)
    has_base = {"dist_hoop_m", "is_three"}.issubset(df_shots.columns)

    for tr_i, va_i in gkf.split(X, y, groups):
        m_lgb = lgb.LGBMClassifier(**lgb_params).fit(X.iloc[tr_i], y[tr_i])
        oof_lgb[va_i] = m_lgb.predict_proba(X.iloc[va_i])[:, 1]
        m_lr = make_spatial_logreg_pipeline(alpha=10.0, max_iter=500, random_state=random_state)
        m_lr.fit(X.iloc[tr_i], y[tr_i])
        oof_lr[va_i] = m_lr.predict_proba(X.iloc[va_i])[:, 1]
        if has_base:
            m_b = make_spatial_logreg_pipeline(alpha=1.0, max_iter=500, random_state=random_state)
            m_b.fit(df_shots[["dist_hoop_m", "is_three"]].iloc[tr_i], y[tr_i])
            oof_base[va_i] = m_b.predict_proba(df_shots[["dist_hoop_m", "is_three"]].iloc[va_i])[:, 1]

    oof_ens = np.clip(blend_weight * oof_lgb + (1.0 - blend_weight) * oof_lr, 0.02, 0.95)

    final_lgb = lgb.LGBMClassifier(**lgb_params).fit(X, y)
    final_lr = make_spatial_logreg_pipeline(alpha=10.0, max_iter=500, random_state=random_state).fit(X, y)

    bundle: dict[str, Any] = {
        "model": final_lgb,
        "lgb_model": final_lgb,
        "lr_model": final_lr,
        "blend_weight": float(blend_weight),
        "calibrator": None,
        "features": feats,
    }
    metrics: dict[str, Any] = {
        "n_samples": int(len(df_shots)),
        "n_splits": int(eff_splits),
        "oof_roc_auc": round(float(roc_auc_score(y, oof_ens)), 4) if len(np.unique(y)) == 2 else None,
        "oof_brier": round(float(brier_score_loss(y, oof_ens)), 4),
        "oof_logloss": round(float(log_loss(y, np.clip(oof_ens, 1e-6, 1.0 - 1e-6))), 4),
        "baseline_brier": round(float(brier_score_loss(y, oof_base)), 4) if has_base else None,
    }
    return bundle, metrics


def predict_xp(
    bundle: dict[str, Any],
    df_shots: pd.DataFrame,
    shot_value_col: str | None = "shot_value",
) -> np.ndarray:
    """Predict expected points (or make probability if ``shot_value_col`` is None)."""
    probs = predict_make_prob(bundle, df_shots)
    if shot_value_col is not None and shot_value_col in df_shots.columns:
        return probs * df_shots[shot_value_col].to_numpy(dtype=float)
    return probs


def estimate_comparative_lift(
    df_shots: pd.DataFrame,
    treat_col: str,
    outcome_col: str,
    covariates: list[str],
    cluster_col: str = "gameId",
    k_neighbors: int = 5,
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate Doubly Robust ATT, OLS-FE, and k-NN matching lift with cluster bootstrap CIs.

    Args:
        df_shots: Shot-level DataFrame containing treatment, outcome, covariates, and cluster ID.
        treat_col: Binary treatment column name (e.g., ``has_screen``).
        outcome_col: Outcome column name (e.g., ``xp`` or ``points_scored``).
        covariates: Pre-treatment covariate column names.
        cluster_col: Cluster column for match-clustered bootstrap resampling.
        k_neighbors: Number of nearest neighbors for matched ATT comparison.
        n_boot: Number of cluster bootstrap replicates.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary of raw differences, DR-ATT, OLS-FE, k-NN ATT, effective control N,
        and match-clustered 95% confidence intervals.
    """
    return estimate_comparative_att(
        df_sub=df_shots,
        treat_col=treat_col,
        outcome_col=outcome_col,
        covs=covariates,
        cluster_col=cluster_col,
        k_neighbors=k_neighbors,
        n_boot=n_boot,
        seed=seed,
    )
