"""Generate the Diamond Projections logo set.

Outputs into ``data/images/logo/`` (Phase 7):
  - ``mark_full.png``           color mark @ 1024px (master)
  - ``mark_full_512.png``       @ 512px
  - ``mark_full_256.png``       @ 256px
  - ``mark_mono_white.png``     mono white mark @ 256px (for card footers
                                and dark backgrounds)
  - ``mark_mono_navy.png``      mono navy mark @ 256px (for light backgrounds)
  - ``favicon_64.png``          favicon @ 64
  - ``favicon_32.png``          favicon @ 32

Design language:
  - A rhombus (rotated square) — "the diamond" — drawn as a thick
    outline so it reads at small sizes.
  - A short upward-trending arrow emerging from the top-right corner —
    "the projection."

Brand palette (matches ``cards.py``):
  - navy   ``#0d1f3d`` (background, mono-navy mark)
  - mint   ``#4ADE80`` (color mark fill / arrow)
  - gold   ``#FBBF24`` (color mark accent)
  - white  ``#FFFFFF`` (mono-white mark)

Run:
  python scripts/generate_logo.py

The script is idempotent — overwrites existing outputs.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.patches as mp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "images" / "logo"

NAVY = "#0d1f3d"
MINT = "#4ADE80"
GOLD = "#FBBF24"
WHITE = "#FFFFFF"


def _draw_mark(ax, fill: str, accent: str, *, line_w: float = 6.0):
    """Draw the mark inside a [0,1] x [0,1] axes.

    The mark is a rhombus with side length ~0.55 sitting low-center,
    plus an upward arrow rising from its top-right vertex. Fill and
    accent are the rhombus stroke and the arrow color respectively;
    pass identical values for a single-color mono mark.
    """
    cx, cy = 0.50, 0.46
    s = 0.32  # half-diagonal

    # Rhombus vertices (top, right, bottom, left) — slightly squashed
    # vertically so it reads as a baseball diamond, not a square.
    sx = s
    sy = s * 0.95
    pts = [
        (cx, cy + sy),
        (cx + sx, cy),
        (cx, cy - sy),
        (cx - sx, cy),
    ]
    rhombus = mp.Polygon(pts, closed=True,
                         fill=False, edgecolor=fill,
                         linewidth=line_w, joinstyle="miter")
    ax.add_patch(rhombus)

    # Trajectory arrow — clean straight diagonal rising up-and-right
    # from just above the top vertex. Anchored OUTSIDE the rhombus so
    # the line doesn't pierce the edge; reads as the diamond
    # launching the trajectory.
    start = (cx + sx * 0.10, cy + sy * 1.10)
    end = (cx + sx * 0.95, cy + sy * 1.65)
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle="-|>,head_length=0.55,head_width=0.40",
        mutation_scale=line_w * 2.4,
        linewidth=line_w * 1.10,
        color=accent,
        capstyle="round",
    )
    ax.add_patch(arrow)


def _render_to_png(out_path: Path, size_px: int,
                   fill: str, accent: str,
                   *, transparent: bool = True,
                   line_w: float = 6.0):
    dpi = 100
    fig_in = size_px / dpi
    fig, ax = plt.subplots(figsize=(fig_in, fig_in), dpi=dpi)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    if not transparent:
        fig.patch.set_facecolor(NAVY)
        ax.set_facecolor(NAVY)
    _draw_mark(ax, fill=fill, accent=accent, line_w=line_w)
    fig.savefig(out_path, dpi=dpi, transparent=transparent,
                pad_inches=0)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Color mark — mint diamond + gold arrow, on transparent bg
    _render_to_png(OUT_DIR / "mark_full.png", 1024,
                   fill=MINT, accent=GOLD, line_w=24.0)
    _render_to_png(OUT_DIR / "mark_full_512.png", 512,
                   fill=MINT, accent=GOLD, line_w=12.0)
    _render_to_png(OUT_DIR / "mark_full_256.png", 256,
                   fill=MINT, accent=GOLD, line_w=8.0)

    # Mono marks (single-color flats for dark / light footers)
    _render_to_png(OUT_DIR / "mark_mono_white.png", 256,
                   fill=WHITE, accent=WHITE, line_w=8.0)
    _render_to_png(OUT_DIR / "mark_mono_navy.png", 256,
                   fill=NAVY, accent=NAVY, line_w=8.0)

    # Favicons (color mark, transparent bg)
    _render_to_png(OUT_DIR / "favicon_64.png", 64,
                   fill=MINT, accent=GOLD, line_w=4.0)
    _render_to_png(OUT_DIR / "favicon_32.png", 32,
                   fill=MINT, accent=GOLD, line_w=3.0)

    print(f"Wrote {len(list(OUT_DIR.glob('*.png')))} PNGs to {OUT_DIR}")


if __name__ == "__main__":
    main()
