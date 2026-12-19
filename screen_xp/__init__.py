"""Reusable, path-agnostic toolkit for basketball screen detection & spatial shot quality.

Quick start:
    >>> from screen_xp import detect_screens, extract_shot_features, fit_xp_model, predict_xp, estimate_comparative_lift
"""

from screen_xp.core import (
    detect_screens,
    estimate_comparative_lift,
    extract_shot_features,
    fit_xp_model,
    predict_xp,
)

__all__ = [
    "detect_screens",
    "extract_shot_features",
    "fit_xp_model",
    "predict_xp",
    "estimate_comparative_lift",
]
