"""Reproducibly generate assets/fig1_direct_vs_delayed_fiba.jpg from processed data."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mplbasketball import Court

from app.theme import (
    AMBER,
    BG_CARD,
    BORDER,
    COURT_LINE,
    INK,
    INK_MUTED,
    INK_SECONDARY,
    ORANGE,
    ORANGE_BORDER,
    ORANGE_CREAM,
    SLATE,
    TEAL,
    draw_editorial_fiba_court,
)
from src.config import (
    HALF_WIDTH_M,
    PROCESSED_DIR,
    ROOT_DIR,
    THREE_PT_ARC_BREAK_X_M,
    THREE_PT_CORNER_Y_M,
)
from src.delayed_advantage import (
    CAT_DELAYED_1,
    CAT_DELAYED_2,
    CAT_DIRECT,
    CORE_DELAY_CATS,
    compute_delay_profile_summary,
)

DEFAULT_OUTPUT = ROOT_DIR / "assets" / "fig1_direct_vs_delayed_fiba.jpg"


def generate_readme_figure(
    df_delayed: pd.DataFrame | None = None,
    output_path: Path = DEFAULT_OUTPUT,
) -> Path:
    """Build the 2-row README figure: pass-depth bar chart + Direct vs. Delayed FIBA shot maps."""
    if df_delayed is None:
        delayed_path = PROCESSED_DIR / "micro" / "shots_delayed_advantage.parquet"
        if not delayed_path.exists():
            raise FileNotFoundError(
                f"Missing {delayed_path}. Run `uv run python -m src.run_all` first."
            )
        df_delayed = pd.read_parquet(delayed_path)

    hc = (
        df_delayed[df_delayed["in_half_court"].astype(bool)]
        if "in_half_court" in df_delayed.columns
        else df_delayed
    )
    prof_core = compute_delay_profile_summary(df_delayed, CORE_DELAY_CATS, half_court_only=True)

    df_direct = hc[hc["delay_category"] == CAT_DIRECT]
    df_del = hc[hc["delay_category"].isin([CAT_DELAYED_1, CAT_DELAYED_2])]

    fig = plt.figure(figsize=(13.2, 9.6), dpi=160)
    fig.patch.set_facecolor(BG_CARD)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.95, 1.45], hspace=0.38, wspace=0.12)

    # Top row: grouped bar chart across pass-depth categories
    ax_bar = fig.add_subplot(gs[0, :])
    ax_bar.set_facecolor(BG_CARD)
    x = np.arange(len(prof_core))
    width = 0.25

    ax_bar.bar(
        x - width,
        prof_core["Spatial xP"],
        width=width,
        color=ORANGE,
        label="Spatial xP",
        zorder=3,
    )
    ax_bar.bar(
        x,
        prof_core["SkillCorner SQ×V"],
        width=width,
        color=SLATE,
        label="SkillCorner SQ×V",
        zorder=3,
    )
    ax_bar.bar(
        x + width,
        prof_core["Actual PPS (FIBA FGA)"],
        width=width,
        color=TEAL,
        label="Actual PPS (FIBA FGA)",
        zorder=3,
    )

    ax_bar.set_title(
        "Half-Court Quality vs. Actual Conversion by Pass Depth",
        loc="left",
        color=INK,
        fontsize=12.5,
        fontweight="bold",
        pad=22,
        family="serif",
    )
    ax_bar.set_ylabel("Points / shot", color=INK_SECONDARY, fontsize=10)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(
        prof_core["Category"],
        rotation=-14,
        ha="left",
        color=INK_SECONDARY,
        fontsize=9.2,
    )
    ax_bar.set_ylim(0, max(1.42, float(prof_core["Actual PPS (FIBA FGA)"].max()) * 1.12))
    ax_bar.yaxis.grid(True, color=BORDER, linewidth=0.7, alpha=0.8, zorder=0)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["left"].set_color(BORDER)
    ax_bar.spines["bottom"].set_color(BORDER)
    ax_bar.tick_params(colors=INK_SECONDARY)
    ax_bar.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.13),
        ncol=3,
        frameon=False,
        fontsize=9.5,
        labelcolor=INK_SECONDARY,
    )

    # Bottom row: Direct (0p) vs Delayed (1-2p) FIBA half-courts
    court = Court(court_type="fiba", origin="center", units="m")
    panels = [
        (fig.add_subplot(gs[1, 0]), df_direct, f"Direct (0 passes) — N={len(df_direct)}"),
        (
            fig.add_subplot(gs[1, 1]),
            df_del,
            f"Delayed (1–2 passes / Kickout & Swing) — N={len(df_del)}",
        ),
    ]

    for ax, sub, title in panels:
        ax.set_facecolor(BG_CARD)
        draw_editorial_fiba_court(ax, court)
        ax.set_xlim(-14.6, 0.8)
        ax.set_ylim(-8.1, 8.1)
        ax.set_title(title, color=INK, fontsize=11.5, fontweight="bold", pad=8, family="serif")

        for y_sign in (1.0, -1.0):
            y0 = THREE_PT_CORNER_Y_M if y_sign > 0 else -HALF_WIDTH_M
            ax.add_patch(
                Rectangle(
                    (-14.0, y0),
                    THREE_PT_ARC_BREAK_X_M - (-14.0),
                    HALF_WIDTH_M - THREE_PT_CORNER_Y_M,
                    facecolor="#FFF7ED",
                    alpha=0.85,
                    edgecolor=ORANGE,
                    linewidth=1.0,
                    linestyle="--",
                    zorder=1,
                )
            )

        if sub.empty:
            ax.text(-7.0, 0.0, "No shots", color=INK_MUTED, ha="center", va="center", fontsize=11)
            continue

        is_c3 = sub["is_corner_3"].astype(bool)
        non_c3 = sub[~is_c3]
        if not non_c3.empty:
            m_nc = non_c3["outcome"].fillna(False).astype(bool)
            ax.scatter(
                non_c3.loc[m_nc, "loc_x_m"],
                non_c3.loc[m_nc, "loc_y_m"],
                c=SLATE,
                marker="o",
                s=38,
                edgecolors="#FFFFFF",
                linewidths=0.55,
                alpha=0.82,
                zorder=4,
            )
            ax.scatter(
                non_c3.loc[~m_nc, "loc_x_m"],
                non_c3.loc[~m_nc, "loc_y_m"],
                c=COURT_LINE,
                marker="x",
                s=34,
                linewidths=1.15,
                alpha=0.72,
                zorder=3,
            )

        c3 = sub[is_c3]
        if not c3.empty:
            m_c3 = c3["outcome"].fillna(False).astype(bool)
            ax.scatter(
                c3.loc[m_c3, "loc_x_m"],
                c3.loc[m_c3, "loc_y_m"],
                c=ORANGE,
                marker="*",
                s=150,
                edgecolors="#FFFFFF",
                linewidths=0.7,
                alpha=0.98,
                zorder=6,
            )
            ax.scatter(
                c3.loc[~m_c3, "loc_x_m"],
                c3.loc[~m_c3, "loc_y_m"],
                c=AMBER,
                marker="*",
                s=120,
                edgecolors=INK,
                linewidths=0.55,
                alpha=0.85,
                zorder=5,
            )

        c3_share = float(is_c3.mean() * 100.0)
        c3_fga = c3[c3["is_fiba_fga"].astype(bool)]
        c3_pps = float(c3_fga["points_field"].sum() / len(c3_fga)) if len(c3_fga) else 0.0
        ax.text(
            -0.3,
            -7.5,
            f"Corner 3: {int(is_c3.sum())} ({c3_share:.1f}%) · PPS {c3_pps:.2f}",
            color=ORANGE,
            fontsize=8.8,
            fontweight="bold",
            ha="right",
            va="bottom",
            bbox=dict(
                boxstyle="round,pad=0.32",
                facecolor=ORANGE_CREAM,
                edgecolor=ORANGE_BORDER,
                alpha=0.95,
            ),
        )

    handles = [
        Line2D([0], [0], marker="o", color="none", label="Standard make", markerfacecolor=SLATE, markersize=7),
        Line2D([0], [0], marker="x", color=COURT_LINE, label="Standard miss", markersize=7, linestyle="None"),
        Line2D([0], [0], marker="*", color="none", label="Corner 3 make", markerfacecolor=ORANGE, markersize=11),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            label="Corner 3 miss",
            markerfacecolor=AMBER,
            markeredgecolor=INK,
            markersize=10,
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        labelcolor=INK_SECONDARY,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.01),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight", facecolor=BG_CARD)
    plt.close(fig)
    print(f"Saved README figure -> {output_path}")
    return output_path


if __name__ == "__main__":
    generate_readme_figure()
