"""Backward-compatible shim exporting delayed advantage helpers used in tests/scripts."""

from __future__ import annotations

from app.components.study_findings_tab import _plot_fiba_direct_vs_delayed_courts
from src.delayed_advantage import (
    CAT_DELAYED_1,
    CAT_DELAYED_2,
    CAT_DIRECT,
    CAT_TWO_MAN_1P,
    CORE_DELAY_CATS,
    compute_delay_profile_summary,
)

CORE_CATS = [CAT_DIRECT, CAT_DELAYED_1, CAT_DELAYED_2]
compute_delayed_advantage_summary = compute_delay_profile_summary

__all__ = [
    "CAT_DIRECT",
    "CAT_TWO_MAN_1P",
    "CAT_DELAYED_1",
    "CAT_DELAYED_2",
    "CORE_CATS",
    "CORE_DELAY_CATS",
    "compute_delayed_advantage_summary",
    "_plot_fiba_direct_vs_delayed_courts",
]
