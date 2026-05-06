"""Render the model-pipeline diagram for the methodology page.

Outputs ``data/images/methodology/pipeline.png``: a horizontal flow
diagram showing how a prospect's data moves through the model.
Re-run this script if the pipeline changes.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/render_methodology_diagram.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT = (Path(__file__).resolve().parent.parent
       / "data" / "images" / "methodology" / "pipeline.png")

# Brand-aligned palette (matches the rendered cards' color cues)
COLOR_INPUT   = "#1f77b4"  # blue
COLOR_MILBE   = "#2ca02c"  # green
COLOR_COMP    = "#ff7f0e"  # orange
COLOR_GBM     = "#17becf"  # teal
COLOR_CAL     = "#9467bd"  # purple
COLOR_FV      = "#bcbd22"  # olive
COLOR_TIER8   = "#d62728"  # red
COLOR_OUTPUT  = "#8c564b"  # brown
COLOR_BG      = "#fafafa"
COLOR_BOX_BG  = "white"
COLOR_TEXT    = "#212121"
COLOR_ARROW   = "#555555"


def _box(ax, x, y, w, h, title, sub, edge):
    """Rounded rectangle with title + subtitle text."""
    box = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.05,rounding_size=0.10",
        facecolor=COLOR_BOX_BG, edgecolor=edge, linewidth=2,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.20, title,
            ha="center", va="top", fontsize=11, fontweight="bold",
            color=edge)
    ax.text(x + w / 2, y + h / 2 - 0.08, sub,
            ha="center", va="center", fontsize=8.5,
            color=COLOR_TEXT, wrap=True)


def _arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color=COLOR_ARROW, lw=1.6,
                        connectionstyle="arc3"),
    )


def render() -> Path:
    fig, ax = plt.subplots(figsize=(15, 7.2))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor(COLOR_BG)
    fig.patch.set_facecolor(COLOR_BG)

    # Top row — main pipeline
    boxes = [
        # x, y, title, subtitle, color
        (0.2,  4.2, 2.0, 1.6, "Prospect Input",
         "Stats, scouting,\nbio, draft data", COLOR_INPUT),
        (2.6,  4.2, 2.0, 1.6, "MiLBe",
         "Translate stats to\nMLB scale per\nleague-year", COLOR_MILBE),
        (5.0,  4.2, 2.0, 1.6, "Comp Model",
         "k-NN over\nweighted features\n→ tier_probs", COLOR_COMP),
        (7.4,  4.2, 2.0, 1.6, "GBM Blend",
         "Linear blend\nP_blend = 0.4·P_comp\n+ 0.6·P_GBM", COLOR_GBM),
        (9.8,  4.2, 2.0, 1.6, "Calibrator",
         "Per-bucket Platt\non level_rank\n+ FV prior", COLOR_CAL),
        (12.2, 4.2, 2.0, 1.6, "Tier 8",
         "Bayesian update\non observed MLB\n+ hard floor", COLOR_TIER8),
    ]
    for (x, y, w, h, t, s, c) in [
        (b[0], b[1], b[2], b[3], b[4], b[5], b[6]) for b in boxes
    ]:
        _box(ax, x, y, w, h, t, s, c)

    # Arrows between pipeline boxes
    for i in range(len(boxes) - 1):
        x_end = boxes[i][0] + boxes[i][2]
        x_start = boxes[i+1][0]
        y_mid = boxes[i][1] + boxes[i][3] / 2
        _arrow(ax, x_end, y_mid, x_start, y_mid)

    # Output box on the right
    _box(ax, 14.4, 4.2, 1.4, 1.6, "Output",
         "P(MLBer)\nP(Star)\nTier probs\nProj WAR", COLOR_OUTPUT)
    _arrow(ax, 14.2, 5.0, 14.4, 5.0)

    # Bottom row — the cohort populations each step is fit on
    cohort_y = 1.9
    cohort_h = 1.1
    cohorts = [
        (2.6,  cohort_y, 2.0, cohort_h, "WLS factor fit",
         "All transitions\n(level, year)", COLOR_MILBE),
        (5.0,  cohort_y, 2.0, cohort_h, "Comp pool",
         "Drafts 2005-2010\nwith mature outcomes", COLOR_COMP),
        (7.4,  cohort_y, 2.0, cohort_h, "GBM training",
         "Same comp pool\nas k-NN", COLOR_GBM),
        (9.8,  cohort_y, 2.0, cohort_h, "Holdout 2011-2014",
         "Stage-stratified\nis_mlber labels", COLOR_CAL),
        (12.2, cohort_y, 2.0, cohort_h, "Mature MLBers",
         "Tier-conditioned\nrate-stat priors", COLOR_TIER8),
    ]
    for (x, y, w, h, t, s, c) in cohorts:
        _box(ax, x, y, w, h, t, s, c)
        # Vertical dashed connector to the corresponding pipeline box above
        ax.plot([x + w/2, x + w/2], [y + h, 4.2], "--",
                color=c, alpha=0.5, lw=1.0)

    # Header
    ax.text(8, 7.4, "Diamond Projections — Model Pipeline",
            ha="center", va="center", fontsize=15, fontweight="bold",
            color=COLOR_TEXT)
    ax.text(8, 6.95,
            "How a prospect's input data is transformed into the "
            "headline P(MLBer), P(Star), and projected WAR",
            ha="center", va="center", fontsize=10.5,
            color="#555555", style="italic")

    # Caption row
    ax.text(8, 0.7,
            "↑ Pipeline at projection time (left to right) — each step "
            "transforms the previous step's output\n"
            "↓ Below: the historical cohort each step is fit on",
            ha="center", va="center", fontsize=9.5,
            color="#666666")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=160, bbox_inches="tight",
                facecolor=COLOR_BG, edgecolor="none")
    plt.close(fig)
    return OUT


if __name__ == "__main__":
    p = render()
    print(f"Wrote {p}")
