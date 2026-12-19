"""Centralized editorial light design system for the PySport Analytics Streamlit app.

Inspired by modern sports-analytics editorial dashboards:
- Alabaster canvas (``#F8F9FB``) with crisp white elevated cards (``#FFFFFF``)
- Hairline borders (``#E5E7EB``) and soft neutral shadows
- Serif display headings (``Newsreader``) paired with ``Inter`` sans-serif body & tabular numerals
- Burnt-orange primary accent (``#EA580C``) with warm cream callout surfaces (``#FFFBF5``)
"""

from __future__ import annotations

from html import escape
from typing import Any

import plotly.graph_objects as go
import streamlit as st

# Design tokens
BG_PAGE = "#F8F9FB"
BG_CARD = "#FFFFFF"
BORDER = "#E5E7EB"
BORDER_SUBTLE = "#F1F5F9"

ORANGE = "#EA580C"
ORANGE_SOFT = "#FFF7ED"
ORANGE_CREAM = "#FFFBF5"
ORANGE_BORDER = "#FED7AA"
AMBER = "#F59E0B"

INK = "#0F172A"
INK_SECONDARY = "#475569"
INK_MUTED = "#64748B"

SLATE = "#334155"
TEAL = "#0D9488"
BLUE = "#0369A1"
GREEN_BG = "#DCFCE7"
GREEN_INK = "#15803D"
AMBER_BG = "#FEF3C7"
AMBER_INK = "#B45309"
RED = "#DC2626"

COURT_BG = "#F8FAFC"
COURT_PAINT = "#EEF2F7"
COURT_LINE = "#94A3B8"

_BASKETBALL_SVG = (
    '<svg width="30" height="30" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<circle cx="16" cy="16" r="14" fill="#EA580C" stroke="#0F172A" stroke-width="1.5"/>'
    '<path d="M2 16H30" stroke="#0F172A" stroke-width="1.35"/>'
    '<path d="M16 2V30" stroke="#0F172A" stroke-width="1.35"/>'
    '<path d="M6.5 6.2C10.5 10.2 10.5 21.8 6.5 25.8" stroke="#0F172A" stroke-width="1.35" stroke-linecap="round"/>'
    '<path d="M25.5 6.2C21.5 10.2 21.5 21.8 25.5 25.8" stroke="#0F172A" stroke-width="1.35" stroke-linecap="round"/>'
    '</svg>'
)


def inject_editorial_css() -> None:
    """Inject editorial typography, card surfaces, underline tabs, and light styling."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;0,6..72,700;1,6..72,500&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: {INK};
        }}

        .stApp {{
            background-color: {BG_PAGE};
        }}

        /* Hide Streamlit's default top color bar */
        header[data-testid="stHeader"] {{
            background: transparent;
            height: 0.75rem;
        }}
        div[data-testid="stDecoration"] {{
            display: none;
        }}

        .main .block-container {{
            padding-top: 1.0rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }}

        /* Hide sidebar and collapse control completely */
        section[data-testid="stSidebar"],
        div[data-testid="collapsedControl"],
        button[data-testid="stExpandSidebarButton"] {{
            display: none !important;
        }}

        /* Masthead */
        .ps-masthead {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: {BG_CARD};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 0.7rem 1.15rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}
        .ps-brand {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
        }}
        .ps-brand-title {{
            font-family: 'Newsreader', Georgia, serif;
            font-weight: 700;
            font-size: 1.02rem;
            letter-spacing: 0.04em;
            color: {INK};
            line-height: 1.1;
        }}
        .ps-brand-sub {{
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.09em;
            color: {INK_MUTED};
            margin-top: 0.12rem;
        }}
        .ps-masthead-pills {{
            display: flex;
            gap: 0.45rem;
            flex-wrap: wrap;
        }}
        .ps-meta-pill {{
            font-size: 0.72rem;
            font-weight: 500;
            color: {INK_SECONDARY};
            background: {BG_PAGE};
            border: 1px solid {BORDER};
            border-radius: 7px;
            padding: 0.28rem 0.62rem;
        }}

        /* Hero */
        .ps-hero {{
            margin: 0.35rem 0 1.05rem 0;
        }}
        .ps-kicker {{
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: {ORANGE};
            margin-bottom: 0.28rem;
        }}
        .ps-hero-title {{
            font-family: 'Newsreader', Georgia, serif;
            font-size: 2.35rem;
            font-weight: 600;
            line-height: 1.12;
            letter-spacing: -0.02em;
            color: {INK};
            margin: 0 0 0.4rem 0;
        }}
        .ps-hero-sub {{
            font-size: 0.96rem;
            color: {INK_SECONDARY};
            margin: 0;
            line-height: 1.45;
        }}

        /* Simple neutral takeaway callout */
        .ps-takeaway {{
            background: {BG_CARD};
            border: 1px solid {BORDER};
            border-radius: 6px;
            padding: 0.72rem 1.0rem;
            font-size: 0.9rem;
            line-height: 1.5;
            color: {INK_SECONDARY};
            margin: 0.4rem 0 1.1rem 0;
        }}
        .ps-takeaway strong {{
            color: {INK};
            font-weight: 600;
        }}

        /* Editorial KPI cards */
        .ps-kpi-card {{
            background: {BG_CARD};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 1.05rem 1.15rem 0.92rem 1.15rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            height: 100%;
            margin-bottom: 0.65rem;
        }}
        .ps-kpi-title {{
            font-size: 0.79rem;
            font-weight: 600;
            color: {INK_SECONDARY};
            margin-bottom: 0.35rem;
        }}
        .ps-kpi-value {{
            font-family: 'Newsreader', Georgia, serif;
            font-size: 2.0rem;
            font-weight: 700;
            color: {INK};
            line-height: 1.05;
            font-variant-numeric: tabular-nums;
            margin-bottom: 0.38rem;
        }}
        .ps-kpi-delta-row {{
            display: flex;
            align-items: center;
            gap: 0.45rem;
            flex-wrap: wrap;
            font-size: 0.78rem;
            color: {INK_MUTED};
            margin-bottom: 0.62rem;
            min-height: 1.3rem;
        }}
        .ps-pill-pos {{
            display: inline-block;
            background: {GREEN_BG};
            color: {GREEN_INK};
            font-size: 0.7rem;
            font-weight: 600;
            padding: 0.1rem 0.48rem;
            border-radius: 999px;
        }}
        .ps-pill-amber {{
            display: inline-block;
            background: {AMBER_BG};
            color: {AMBER_INK};
            font-size: 0.7rem;
            font-weight: 600;
            padding: 0.1rem 0.48rem;
            border-radius: 999px;
        }}
        .ps-bar-track {{
            width: 100%;
            height: 4px;
            background: {BORDER_SUBTLE};
            border-radius: 999px;
            overflow: hidden;
            margin-bottom: 0.45rem;
        }}
        .ps-bar-fill {{
            height: 100%;
            background: linear-gradient(90deg, #F97316 0%, #EA580C 100%);
            border-radius: 999px;
        }}
        .ps-kpi-foot {{
            font-size: 0.73rem;
            color: {INK_MUTED};
        }}

        /* Elevated white section card & benchmark table */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: {BG_CARD};
            border: 1px solid {BORDER} !important;
            border-radius: 12px !important;
            padding: 1.05rem 1.15rem !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}
        .ps-card {{
            background: {BG_CARD};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            margin-bottom: 0.9rem;
        }}
        .ps-card-title {{
            font-family: 'Newsreader', Georgia, serif;
            font-size: 1.25rem;
            font-weight: 600;
            color: {INK};
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.01em;
        }}
        .ps-card-sub {{
            font-size: 0.8rem;
            color: {INK_MUTED};
            margin: 0 0 0.85rem 0;
        }}
        .ps-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.84rem;
        }}
        .ps-table th {{
            text-align: left;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: {INK_MUTED};
            padding: 0.5rem 0.6rem;
            border-bottom: 1px solid {BORDER};
        }}
        .ps-table td {{
            padding: 0.68rem 0.6rem;
            border-bottom: 1px solid {BORDER_SUBTLE};
            color: {INK};
            vertical-align: middle;
            font-variant-numeric: tabular-nums;
        }}
        .ps-table tr:last-child td {{
            border-bottom: none;
        }}
        .ps-table tr.ps-row-highlight {{
            background: {ORANGE_CREAM};
        }}
        .ps-table tr.ps-row-highlight td:first-child {{
            font-weight: 600;
            color: {INK};
        }}
        .ps-inline-bar {{
            width: 100%;
            max-width: 150px;
            height: 5px;
            background: {BORDER_SUBTLE};
            border-radius: 999px;
            overflow: hidden;
            margin-top: 0.28rem;
        }}
        .ps-inline-bar-fill {{
            height: 100%;
            background: linear-gradient(90deg, #FB923C 0%, #EA580C 100%);
            border-radius: 999px;
        }}

        /* Mini stat row inside right card */
        .ps-mini-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.6rem;
            margin-top: 0.55rem;
        }}
        .ps-mini-tile {{
            background: {BG_PAGE};
            border: 1px solid {BORDER};
            border-radius: 8px;
            padding: 0.6rem 0.75rem;
        }}
        .ps-mini-label {{
            font-size: 0.7rem;
            font-weight: 600;
            color: {INK_MUTED};
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .ps-mini-val {{
            font-family: 'Newsreader', Georgia, serif;
            font-size: 1.35rem;
            font-weight: 700;
            color: {ORANGE};
            line-height: 1.15;
            margin-top: 0.12rem;
            font-variant-numeric: tabular-nums;
        }}
        .ps-mini-note {{
            font-size: 0.72rem;
            color: {INK_SECONDARY};
            margin-top: 0.1rem;
        }}

        /* Editorial underline tabs */
        button[data-baseweb="tab"] {{
            font-family: 'Inter', sans-serif !important;
            font-size: 0.9rem !important;
            font-weight: 500 !important;
            color: {INK_MUTED} !important;
            background: transparent !important;
            padding: 0.55rem 0.15rem 0.65rem 0.15rem !important;
            margin-right: 1.4rem !important;
            border-bottom: 2.5px solid transparent !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {INK} !important;
            font-weight: 600 !important;
            border-bottom: 2.5px solid {ORANGE} !important;
        }}
        div[data-baseweb="tab-list"] {{
            border-bottom: 1px solid {BORDER} !important;
            gap: 0.1rem !important;
            margin-bottom: 0.9rem !important;
        }}
        div[data-baseweb="tab-highlight"] {{
            display: none !important;
        }}
        div[data-baseweb="tab-border"] {{
            display: none !important;
        }}

        /* Streamlit native headings in serif */
        .main h2, .main h3 {{
            font-family: 'Newsreader', Georgia, serif;
            color: {INK};
            letter-spacing: -0.015em;
            font-weight: 600;
        }}
        .main h4 {{
            font-family: 'Inter', sans-serif;
            color: {INK};
            font-weight: 600;
            letter-spacing: -0.01em;
        }}

        /* Native st.metric elevated white card look */
        div[data-testid="stMetric"] {{
            background: {BG_CARD};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 0.78rem 0.95rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}
        div[data-testid="stMetricLabel"] {{
            color: {INK_MUTED};
            font-size: 0.78rem;
            font-weight: 600;
        }}
        div[data-testid="stMetricValue"] {{
            font-family: 'Newsreader', Georgia, serif;
            color: {INK};
            font-weight: 700;
        }}

        /* Expanders */
        div[data-testid="stExpander"] {{
            background: {BG_CARD};
            border: 1px solid {BORDER};
            border-radius: 10px;
            overflow: hidden;
        }}

        /* Dataframes subtle border */
        div[data-testid="stDataFrame"] {{
            border: 1px solid {BORDER};
            border-radius: 10px;
            overflow: hidden;
            background: {BG_CARD};
        }}

        /* Radio pills */
        div[role="radiogroup"] label {{
            font-size: 0.85rem;
            font-weight: 500;
            color: {INK_SECONDARY};
        }}

        /* Dividers */
        hr {{
            border: none;
            border-top: 1px solid {BORDER};
            margin: 1.35rem 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_masthead() -> None:
    """Render top white editorial masthead with basketball mark and scope badges."""
    st.markdown(
        f"""
        <div class="ps-masthead">
          <div class="ps-brand">
            {_BASKETBALL_SVG}
            <div>
              <div class="ps-brand-title">PYSPORT ANALYTICS</div>
              <div class="ps-brand-sub">LIGA ACB 2025–2026</div>
            </div>
          </div>
          <div class="ps-masthead-pills">
            <span class="ps-meta-pill">FIBA 28 m × 15 m</span>
            <span class="ps-meta-pill">25 fps Tracking</span>
            <span class="ps-meta-pill">Package: screen_xp</span>
            <span class="ps-meta-pill">MIT License</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(kicker: str, title: str, subtitle: str = "") -> None:
    """Render editorial serif hero header."""
    sub_html = f'<p class="ps-hero-sub">{escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f"""
        <div class="ps-hero">
          <div class="ps-kicker">{escape(kicker)}</div>
          <h1 class="ps-hero-title">{escape(title)}</h1>
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_takeaway_banner(lead: str, body: str) -> None:
    """Render warm cream callout banner with burnt-orange left accent bar."""
    st.markdown(
        f"""
        <div class="ps-takeaway">
          <strong>{escape(lead)}</strong> {escape(body)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    title: str,
    value: str,
    delta_text: str,
    progress_pct: float,
    footnote: str,
    pill_text: str | None = None,
    pill_tone: str = "pos",
) -> None:
    """Render one elevated white KPI card with thin burnt-orange progress bar."""
    pct = max(0.0, min(100.0, float(progress_pct)))
    pill_html = ""
    if pill_text:
        cls = "ps-pill-pos" if pill_tone == "pos" else "ps-pill-amber"
        pill_html = f'<span class="{cls}">{escape(pill_text)}</span>'
    st.markdown(
        f"""
        <div class="ps-kpi-card">
          <div class="ps-kpi-title">{escape(title)}</div>
          <div class="ps-kpi-value">{escape(value)}</div>
          <div class="ps-kpi-delta-row">
            <span>{escape(delta_text)}</span>{pill_html}
          </div>
          <div class="ps-bar-track"><div class="ps-bar-fill" style="width:{pct:.1f}%;"></div></div>
          <div class="ps-kpi-foot">{escape(footnote)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_benchmark_table(
    title: str,
    subtitle: str,
    rows: list[dict[str, Any]],
) -> None:
    """Render editorial HTML benchmark card table with inline orange AUC bars."""
    body_html: list[str] = []
    for r in rows:
        auc = r.get("auc")
        auc_str = f"{auc:.4f}" if isinstance(auc, (int, float)) else "—"
        bar_w = max(0.0, min(100.0, ((float(auc) - 0.50) / 0.25) * 100.0)) if isinstance(auc, (int, float)) else 0.0
        brier = r.get("brier")
        brier_str = f"{brier:.4f}" if isinstance(brier, (int, float)) else "—"
        ll = r.get("logloss")
        ll_str = f"{ll:.4f}" if isinstance(ll, (int, float)) else "—"
        row_cls = ' class="ps-row-highlight"' if r.get("highlight") else ""
        body_html.append(
            f"<tr{row_cls}>"
            f"<td>{escape(str(r.get('model', '')))}</td>"
            f"<td><div>{auc_str}</div>"
            f'<div class="ps-inline-bar"><div class="ps-inline-bar-fill" style="width:{bar_w:.1f}%;"></div></div></td>'
            f"<td>{brier_str}</td>"
            f"<td>{ll_str}</td>"
            f'<td style="color:{INK_SECONDARY};">{escape(str(r.get("note", "")))}</td>'
            f"</tr>"
        )
    st.markdown(
        f"""
        <div class="ps-card">
          <div class="ps-card-title">{escape(title)}</div>
          <div class="ps-card-sub">{escape(subtitle)}</div>
          <table class="ps-table">
            <thead>
              <tr>
                <th>Model Type</th>
                <th>OOF ROC-AUC</th>
                <th>OOF Brier</th>
                <th>Log-Loss</th>
                <th>Note</th>
              </tr>
            </thead>
            <tbody>{''.join(body_html)}</tbody>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_editorial_plotly_layout(
    fig: go.Figure,
    title: str | None = None,
    height: int = 380,
    yaxis_title: str | None = None,
    xaxis_title: str | None = None,
    **extra: Any,
) -> go.Figure:
    """Apply clean light editorial styling to any Plotly figure."""
    layout_kwargs: dict[str, Any] = dict(
        template="plotly_white",
        paper_bgcolor=BG_CARD,
        plot_bgcolor=BG_CARD,
        height=height,
        font=dict(family="Inter, -apple-system, sans-serif", color=INK, size=12),
        xaxis=dict(gridcolor=BORDER_SUBTLE, zerolinecolor=BORDER, linecolor=BORDER),
        yaxis=dict(gridcolor=BORDER_SUBTLE, zerolinecolor=BORDER, linecolor=BORDER),
        hoverlabel=dict(bgcolor=BG_CARD, bordercolor=BORDER, font=dict(color=INK, family="Inter, sans-serif")),
    )
    if title is not None:
        layout_kwargs["title"] = dict(text=title, font=dict(family="Newsreader, Georgia, serif", size=17, color=INK), x=0.01, xanchor="left")
    if yaxis_title is not None:
        layout_kwargs["yaxis"]["title"] = yaxis_title
    if xaxis_title is not None:
        layout_kwargs["xaxis"]["title"] = xaxis_title
    layout_kwargs.update(extra)
    fig.update_layout(**layout_kwargs)
    return fig


def draw_editorial_fiba_court(ax: Any, court: Any) -> None:
    """Draw a clean light editorial FIBA half-court via mplbasketball."""
    court.draw(
        ax=ax,
        orientation="hl",
        court_color=COURT_BG,
        paint_color=COURT_PAINT,
        line_color=COURT_LINE,
        line_width=0.055,
    )
