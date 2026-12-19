"""Backward-compatible shim forwarding to the streamlined Tab 1 Study Findings view."""

from __future__ import annotations

from app.components.study_findings_tab import render_study_findings_tab

__all__ = ["render_study_findings_tab"]
