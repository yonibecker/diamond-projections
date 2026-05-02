"""Prospect card renderer — portrait, WTS/JFresh-inspired.

1080x1800 portrait card. Top-down y-cursor layout that fits within the card
boundary. Sections:

    1. Bio header        — name, pos/age, org/level, bio line
    2. Headline + WAR    — tier projection headline, career & peak WAR tiles
    3. Stat chips        — MiLBe stat, K%, BB%, Age vs level
    4. Scouting grades   — FV badge + tool grades (optional)
    5. Tier probabilities — 5 horizontal bars, best → worst (current state)
    6. Odds history      — stacked bar per dev stage (trajectory)
    7. Production        — per-year raw + MiLBe bars (fills remaining space)
    8. Footer            — model version, brand, date
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import matplotlib as mpl
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.transforms import Bbox, TransformedBbox

from diamond_projections.config import DATA_DIR
from diamond_projections.images import get_headshot, get_team_logo


# =========================================================================
# Typography — the card is typeset in Inter (display + body) and
# JetBrains Mono (tabular numerals in WAR tiles, production values,
# tier percentages). Both are purpose-built for data UIs: Inter has
# tight metric heights and clean digit forms at small sizes, and
# JetBrains Mono's digits are wider than its letters so columns of
# stats line up cleanly. The .ttf files live in data/fonts/ and are
# registered with matplotlib's font manager on the first render.
# =========================================================================
_FONT_DIR = DATA_DIR / "fonts"
_FONTS_REGISTERED = False

_SANS_FALLBACKS = [
    "Inter",
    "Helvetica Neue", "Helvetica",
    "Arial", "Liberation Sans", "DejaVu Sans",
]
_MONO_FALLBACKS = [
    "JetBrains Mono",
    "SF Mono", "Menlo", "Monaco",
    "Consolas", "Liberation Mono", "DejaVu Sans Mono",
]


def _register_fonts():
    """Register bundled Roboto TTFs with matplotlib's font manager.

    Idempotent — running twice is a no-op. Safe to call at every render.
    """
    global _FONTS_REGISTERED
    if _FONTS_REGISTERED:
        return
    if not _FONT_DIR.exists():
        _FONTS_REGISTERED = True
        return
    import matplotlib.font_manager as fm
    added = False
    for ttf in _FONT_DIR.glob("*.ttf"):
        try:
            fm.fontManager.addfont(str(ttf))
            added = True
        except Exception as e:
            logger.debug("Could not register %s: %s", ttf, e)
    if added:
        logger.debug("Registered %d bundled font files",
                     len(list(_FONT_DIR.glob('*.ttf'))))
    _FONTS_REGISTERED = True


def _apply_card_typography():
    _register_fonts()
    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = _SANS_FALLBACKS
    mpl.rcParams["font.monospace"] = _MONO_FALLBACKS
    mpl.rcParams["text.hinting"] = "auto"
    mpl.rcParams["text.hinting_factor"] = 8
    mpl.rcParams["axes.unicode_minus"] = False

logger = logging.getLogger(__name__)

# =========================================================================
# Palette
# =========================================================================
BG_COLOR = "#0b1220"
CARD_BG = "#131c30"
PANEL_BG = "#1a2540"
ACCENT_BAND = "#0f3460"
DIVIDER = "#2a3a5e"
HIGHLIGHT = "#e94560"

TEXT_PRIMARY = "#f5f7fa"
TEXT_SECONDARY = "#b4bccd"
TEXT_MUTED = "#6b7590"
CHIP_BG = "#1f2c4a"

ACCENT_GREEN = "#5EEDB8"
ACCENT_GOLD = "#FFD54F"

TIER_COLORS = {
    "Bust": "#FF6B7A",
    "Platoon-Bench": "#9AA7BE",
    "Starter": "#5EEDB8",
    "All-Star": "#FF8C42",
    "Elite": "#FFD700",
}
TIER_STACK_ORDER = ["Bust", "Platoon-Bench", "Starter", "All-Star", "Elite"]
TIER_KEY = {
    "Bust": "p_bust",
    "Platoon-Bench": "p_platoon",
    "Starter": "p_starter",
    "All-Star": "p_allstar",
    "Elite": "p_elite",
}
TIER_TEXT = {
    "Bust": "#f5f7fa",
    "Platoon-Bench": "#0b1220",
    "Starter": "#0b1220",
    "All-Star": "#0b1220",
    "Elite": "#0b1220",
}
LEGEND_SHORT = {
    "Bust": "Bust", "Platoon-Bench": "Platoon",
    "Starter": "Starter", "All-Star": "All-Star", "Elite": "Elite",
}
TIER_DISPLAY_ORDER = ["Elite", "All-Star", "Starter", "Platoon-Bench", "Bust"]

# =========================================================================
# Figure: 1080x1620 portrait (slightly shorter than 9:16 after combining
# the tier-probability and odds-history sections). Still Twitter/X-friendly
# and leaves room for the headshot + team logo in the bio band.
# =========================================================================
FIG_W_IN, FIG_H_IN, DPI = 7.2, 8.4, 150
MARGIN_X = 0.055
CONTENT_W = 1 - 2 * MARGIN_X
# Standardized vertical gap between top-level card sections. Every
# section helper returns `y - SECTION_GAP` so spacing is uniform.
SECTION_GAP = 0.032


# =========================================================================
# Primitives
# =========================================================================
def _rect(ax, x, y, w, h, face, edge="none", alpha=1.0, pad=0.004):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad}",
        facecolor=face, edgecolor=edge, alpha=alpha,
    ))


def _divider(ax, y, color=DIVIDER, alpha=0.5, inset=0.15):
    ax.plot([MARGIN_X + inset, 1 - MARGIN_X - inset], [y, y],
            color=color, linewidth=0.7, alpha=alpha)


def _section_title(ax, y, text, color=TEXT_SECONDARY):
    ax.text(0.5, y, text,
            ha="center", va="center",
            fontsize=8, color=color,
            fontweight="bold", family="sans-serif")


def _fit_font(text, max_width, options, char_scale=0.0088):
    for fs in options:
        if char_scale * fs * len(text) <= max_width:
            return fs
    return options[-1]


def _draw_war_distribution(
    ax, tx, ty, tw, th, samples, expected, conditional,
    label, max_scale, tier_name,
):
    """Compact density-curve WAR tile.

    Layout inside the tile (bottom→top):
        caption (e.g. "PROJ CAREER WAR")
        distribution curve filled, with markers
        axis with expected (white) and if-tier (gold) values
    """
    import numpy as np

    _rect(ax, tx, ty, tw, th, face=CHIP_BG, pad=0.004)
    cx = tx + tw / 2

    # Footer caption
    ax.text(cx, ty + th * 0.10, label,
            ha="center", va="center",
            fontsize=6.5, color=TEXT_MUTED, fontweight="bold")

    # Plot area (leave room for caption + top labels)
    pad_x = 0.012
    plot_x0 = tx + pad_x
    plot_x1 = tx + tw - pad_x
    plot_w = plot_x1 - plot_x0
    plot_y0 = ty + th * 0.22    # just above caption
    plot_y1 = ty + th * 0.62    # leaves top for number labels
    plot_h = plot_y1 - plot_y0

    # Smooth density via Gaussian KDE. Comp-sample WARs are effectively
    # discrete (~30 distinct comp values), so a histogram renders as
    # spikes. KDE with Silverman's rule × 1.4 rounds the distribution
    # into a proper bell-curve-family shape while still preserving
    # bimodality when the comps cluster at two poles (e.g. "Elite or
    # Bust" sets).
    if not samples or len(samples) < 2:
        ax.text(cx, ty + th * 0.50, f"{expected:.1f}",
                ha="center", va="center",
                fontsize=18, color=TEXT_PRIMARY,
                fontweight="bold", family="monospace")
        return

    s = np.clip(np.asarray(samples, dtype=float), 0.0, max_scale)
    x_grid = np.linspace(0.0, max_scale, 200)

    try:
        from scipy.stats import gaussian_kde
        if float(np.std(s)) > 1e-6:
            kde = gaussian_kde(s)
            kde.set_bandwidth(bw_method=kde.factor * 1.4)
            density = kde(x_grid)
        else:
            density = np.zeros_like(x_grid)
            density[np.argmin(np.abs(x_grid - s.mean()))] = 1.0
    except Exception:
        # Fallback: 40-bin histogram + wide Gaussian-like smoothing
        counts, edges = np.histogram(s, bins=40, range=(0, max_scale))
        kernel = np.array([1, 4, 6, 4, 1], dtype=float)
        kernel /= kernel.sum()
        smoothed = np.convolve(counts, kernel, mode="same")
        centers = (edges[:-1] + edges[1:]) / 2
        density = np.interp(x_grid, centers, smoothed)

    if density.max() > 0:
        density = density / density.max()

    cx_curve = plot_x0 + (x_grid / max_scale) * plot_w
    cy_curve = plot_y0 + density * plot_h

    # Filled area
    ax.fill_between(cx_curve, plot_y0, cy_curve,
                    color=ACCENT_GREEN, alpha=0.25, zorder=3)
    # Outline
    ax.plot(cx_curve, cy_curve,
            color=ACCENT_GREEN, linewidth=1.2, alpha=0.9, zorder=4)
    # Baseline
    ax.plot([plot_x0, plot_x1], [plot_y0, plot_y0],
            color=DIVIDER, linewidth=0.8, alpha=0.7, zorder=2)

    # Helper to map WAR value to x in the tile
    def _to_x(v):
        v = max(0.0, min(float(v), max_scale))
        return plot_x0 + (v / max_scale) * plot_w

    # Expected marker (white vertical line + dot at baseline)
    ex = _to_x(expected)
    ax.plot([ex, ex], [plot_y0, plot_y1],
            color=TEXT_PRIMARY, linewidth=1.0, alpha=0.95, zorder=6)
    ax.scatter([ex], [plot_y0], s=18,
               color=TEXT_PRIMARY, edgecolors="none", zorder=7)
    # If-tier marker (gold)
    if conditional and conditional > 0:
        cxv = _to_x(conditional)
        ax.plot([cxv, cxv], [plot_y0, plot_y1],
                color=ACCENT_GOLD, linewidth=1.0, alpha=0.95, zorder=6)
        ax.scatter([cxv], [plot_y0], s=18,
                   color=ACCENT_GOLD, edgecolors="none", zorder=7)

    # Number labels above the markers (don't overlap each other)
    top_y = ty + th * 0.82
    if conditional and conditional > 0 and abs(conditional - expected) > max_scale * 0.10:
        ax.text(ex, top_y, f"{expected:.1f}",
                ha="center", va="center",
                fontsize=14, color=TEXT_PRIMARY,
                fontweight="bold", family="monospace")
        ax.text(_to_x(conditional), top_y - 0.008,
                f"{conditional:.0f}",
                ha="center", va="top",
                fontsize=9, color=ACCENT_GOLD,
                fontweight="bold", family="monospace")
    else:
        # Markers close together — show just expected big
        ax.text(ex, top_y, f"{expected:.1f}",
                ha="center", va="center",
                fontsize=15, color=TEXT_PRIMARY,
                fontweight="bold", family="monospace")
    # Small "if {tier}" caption at top-right of the tile
    if conditional and conditional > 0 and tier_name:
        ax.text(plot_x1, ty + th * 0.96, f"if {tier_name} ↓",
                ha="right", va="top",
                fontsize=6, color=ACCENT_GOLD, fontweight="bold")


def _place_image(fig, ax, img_path, x, y, w, h, circular=False):
    """Place an image at parent-axes coords (x, y, w, h) where x/y are the
    LOWER-LEFT corner. Optionally mask to a circle.

    The parent ax runs [0,1] × [0,1] and is positioned across the full
    figure (subplots_adjust 0/1/0/1), so axes coords == figure coords.
    """
    try:
        img = mpimg.imread(str(img_path))
    except Exception as e:
        logger.debug("Could not load image %s: %s", img_path, e)
        return
    ax_img = fig.add_axes([x, y, w, h])
    ax_img.axis("off")
    ax_img.set_xticks([])
    ax_img.set_yticks([])
    ax_img.imshow(img)
    if circular:
        patch = Circle((0.5, 0.5), 0.5,
                       transform=ax_img.transAxes, facecolor="none")
        ax_img.add_patch(patch)
        for im in ax_img.get_images():
            im.set_clip_path(patch)


# =========================================================================
# 1. Bio header
# =========================================================================
def _draw_bio(ax, y_top, data, fig=None):
    name = data.get("name", "Unknown")
    position = data.get("position", "?")
    age = data.get("age", "?")
    org = data.get("org", "")
    team = data.get("team", "")
    level = data.get("level", "")
    draft_year = data.get("draft_year", "")
    is_international = data.get("is_international", False)
    signing_bonus = data.get("signing_bonus")
    school_type = data.get("school_type")
    country = data.get("country")
    height_in = data.get("height_inches")
    weight_lb = data.get("weight_lbs")
    mlb_debut_year = data.get("mlb_debut_year")
    mlb_usage = data.get("mlb_usage")
    mlb_id = data.get("mlb_id")

    band_h = 0.085
    band_y = y_top - band_h
    _rect(ax, MARGIN_X, band_y, CONTENT_W, band_h,
          face=ACCENT_BAND, pad=0.006)

    # Aspect-correction: a figure-width fraction `fw` and a figure-height
    # fraction `fh = fw * FIG_W_IN / FIG_H_IN` describe the same absolute
    # pixels in each direction. So to draw a SQUARE image inside our
    # portrait figure, pass `w = fw, h = fw * FIG_W_IN / FIG_H_IN`.
    ASPECT = FIG_W_IN / FIG_H_IN   # ≈ 0.667 for 1080×1620

    # ----- Left: circular headshot -----
    head_h = band_h * 0.85
    head_w = head_h * ASPECT
    head_x = MARGIN_X + 0.012
    head_y = band_y + (band_h - head_h) / 2
    head_path = get_headshot(mlb_id) if mlb_id else None
    if head_path and fig is not None:
        _place_image(fig, ax, head_path,
                     head_x, head_y, head_w, head_h,
                     circular=True)
    else:
        # Fallback: filled circle with a simple silhouette icon (head +
        # shoulders) instead of an empty ring, so missing headshots
        # don't leave a bare hole in the bio band.
        cx = head_x + head_w / 2
        cy = head_y + head_h / 2
        ax.add_patch(Circle(
            (cx, cy),
            head_w / 2,
            facecolor=PANEL_BG, edgecolor=DIVIDER,
            linewidth=0.8, transform=ax.transData,
        ))
        # Head (small circle, upper portion) — aspect-corrected radius
        head_r = head_w * 0.18
        head_cy = cy + head_h * 0.12
        ax.add_patch(Circle(
            (cx, head_cy),
            head_r,
            facecolor=TEXT_MUTED, edgecolor="none", alpha=0.5,
        ))
        # Shoulders (wide arc — approximated with a thick horizontal
        # elongated ellipse clipped to the outer circle). Rendered as
        # a filled box that reads like shoulder silhouette at card scale.
        shoulder_h = head_h * 0.28
        shoulder_w = head_w * 0.70
        ax.add_patch(FancyBboxPatch(
            (cx - shoulder_w / 2, cy - head_h * 0.48),
            shoulder_w, shoulder_h,
            boxstyle="round,pad=0",
            facecolor=TEXT_MUTED, edgecolor="none", alpha=0.5,
        ))

    # ----- Right: team logo (square) -----
    logo_h = band_h * 0.78
    logo_w = logo_h * ASPECT
    logo_x = 1 - MARGIN_X - 0.012 - logo_w
    logo_y = band_y + (band_h - logo_h) / 2
    logo_team = team or org
    logo_path = get_team_logo(logo_team)
    if logo_path and fig is not None:
        _place_image(fig, ax, logo_path,
                     logo_x, logo_y, logo_w, logo_h)

    # ----- Middle: bio text -----
    text_left = head_x + head_w + 0.014
    text_right = logo_x - 0.012 if logo_path else 1 - MARGIN_X - 0.020

    # Row 1: name + pos/age
    row1_y = y_top - 0.020
    right_label = f"{position} · Age {age}"
    name_fs = _fit_font(name, text_right - text_left - 0.10,
                        (20, 18, 16, 14), char_scale=0.0072)
    ax.text(text_left, row1_y, name,
            ha="left", va="center",
            fontsize=name_fs, color=TEXT_PRIMARY, fontweight="bold")
    ax.text(text_right, row1_y, right_label,
            ha="right", va="center",
            fontsize=9, color=TEXT_SECONDARY)

    # Row 2: org · level + height/weight
    row2_y = row1_y - 0.023
    org_text = f"{org or team or '—'}  ·  {level or '—'}"
    ax.text(text_left, row2_y, org_text,
            ha="left", va="center",
            fontsize=8.5, color=TEXT_SECONDARY)
    phys = []
    if height_in:
        ft, inch = int(height_in) // 12, int(height_in) % 12
        phys.append(f"{ft}'{inch}\"")
    if weight_lb:
        phys.append(f"{int(weight_lb)} lb")
    if phys:
        ax.text(text_right, row2_y, " · ".join(phys),
                ha="right", va="center",
                fontsize=8, color=TEXT_SECONDARY)

    # Row 3: signing + MLB-debut
    row3_y = row2_y - 0.021
    bits = []
    if is_international:
        bits.append("International signing")
    elif draft_year:
        bits.append(f"Draft {draft_year}")
    if signing_bonus and signing_bonus >= 100_000:
        if signing_bonus >= 1_000_000:
            bits.append(f"${signing_bonus / 1_000_000:.1f}M")
        else:
            bits.append(f"${signing_bonus // 1000:,}K")
    if school_type:
        bits.append(school_type)
    if country:
        bits.append(country)
    if bits:
        ax.text(text_left, row3_y, "  ·  ".join(bits),
                ha="left", va="center",
                fontsize=7, color=TEXT_MUTED)
    if mlb_debut_year:
        debut_txt = f"MLB debut {mlb_debut_year}"
        if mlb_usage:
            debut_txt += f"  ·  {mlb_usage}"
        ax.text(text_right, row3_y, debut_txt,
                ha="right", va="center",
                fontsize=7, color=ACCENT_GREEN, fontweight="bold")

    # Quality / classification badges (MiLBe confidence, two-way). Drawn
    # as a small left-aligned chip strip just under row 3 so they're
    # visible without crowding the bio text. Only render if at least one
    # applies — otherwise the bio band stays clean.
    badge_specs = []
    if data.get("milbe_factor_is_fallback"):
        badge_specs.append(("Low-confidence MiLBe", ACCENT_GOLD))
    if data.get("is_two_way"):
        badge_specs.append(("Two-way", ACCENT_GREEN))
    if badge_specs:
        chip_y = row3_y - 0.020
        chip_h = 0.014
        chip_x = text_left
        for label, color in badge_specs:
            chip_w = 0.012 + 0.0072 * len(label)
            _rect(ax, chip_x, chip_y - chip_h * 0.5, chip_w, chip_h,
                  face=CHIP_BG, edge=color, pad=0.0)
            ax.text(chip_x + chip_w / 2, chip_y, label,
                    ha="center", va="center",
                    fontsize=6.5, color=color, fontweight="bold")
            chip_x += chip_w + 0.008

    # SECTION_GAP: standardized between every section.
    return band_y - SECTION_GAP


# =========================================================================
# 2. Headline + WAR tiles
# =========================================================================
def _draw_headline(ax, y_top, projection):
    """One-row headline: [projection text] · [WAR tiles] · [tier legend]."""
    headline = projection.get("headline") or "Unknown"
    headline_tier = projection.get("headline_tier") or projection.get("role_tier", "Unknown")
    # Show TWO WAR numbers per tile:
    # - Main (big):  EXPECTED career WAR — comp-weighted unconditional
    #                mean. This is the honest central forecast: "the
    #                model's best estimate of his career WAR" averaging
    #                over all plausible outcomes.
    # - Sub (small): IF-TIER career WAR — tier-conditional mean for
    #                the headline tier. This is the aspirational
    #                "if he becomes {Elite|All-Star|...}" number.
    tier_cond = projection.get("tier_conditional_war") or {}
    floor_map = {
        "Elite":         "Elite",
        "All-Star":      "All-Star",
        "Starter":       "Starter",
        "Platoon-Bench": "Platoon-Bench",
        "Bust":          "Platoon-Bench",
    }
    floor = floor_map.get(headline_tier, "Platoon-Bench")
    cond = tier_cond.get(floor) or tier_cond.get("Platoon-Bench") or {}
    conditional_career = cond.get("career", 0) or 0
    conditional_peak = cond.get("peak", 0) or 0
    # Expected = weighted mean over ALL comps (not filtered by tier)
    career_war = projection.get("projected_career_war", 0) or 0
    peak_war = projection.get("projected_peak_war", 0) or 0
    n_comps = projection.get("n_comps_used", 0)
    comp_confidence = projection.get("comp_confidence")

    row_h = 0.120
    row_y = y_top - row_h
    row_top = y_top

    # Two columns now: headline (left), distribution tiles (right).
    # Legend moved out of this row — it lives in the projection
    # trajectory section now.
    col1_w = CONTENT_W * 0.36
    col2_w = CONTENT_W - col1_w - 0.016
    col1_x = MARGIN_X
    col2_x = col1_x + col1_w + 0.016

    # ---- Column 1: CURRENT PROJECTION text + headline + subtitle ----
    ax.text(col1_x, row_top - 0.014, "CURRENT PROJECTION",
            ha="left", va="center",
            fontsize=8, color=TEXT_SECONDARY, fontweight="bold")
    hl_fs = _fit_font(headline, col1_w - 0.005,
                      (22, 20, 18, 16, 14), char_scale=0.0105)
    hl_color = TIER_COLORS.get(headline_tier, TEXT_PRIMARY)
    ax.text(col1_x, row_top - 0.046, headline,
            ha="left", va="center",
            fontsize=hl_fs, color=hl_color, fontweight="bold")
    sub = f"{n_comps} similar historical comps"
    if comp_confidence:
        sub += f"  ·  comp fit: {comp_confidence}"
    ax.text(col1_x, row_top - 0.078, sub,
            ha="left", va="center",
            fontsize=7, color=TEXT_MUTED, style="italic")
    # Probability chips + drift indicators — three small lines below
    # the subtitle. P(MLBer) and P(Star) come straight off the
    # (calibrated) projection. Cohort drift (cross-stage) and
    # run-over-run delta (vs last render) surface when material.
    p_mlber = projection.get("p_mlber")
    p_star = projection.get("p_star")
    chip_y = row_top - 0.093
    if p_mlber is not None:
        chip_line = f"MLBer {p_mlber:.0%}"
        if p_star is not None:
            chip_line += f"  ·  Star {p_star:.0%}"
        ax.text(col1_x, chip_y, chip_line,
                ha="left", va="center",
                fontsize=7.5, color=ACCENT_GREEN,
                fontweight="bold", family="monospace")
        chip_y -= 0.016
    drift = projection.get("drift") or {}
    if drift.get("delta_career_war") is not None:
        delta = drift["delta_career_war"]
        direction = drift.get("direction", "up")
        color = ACCENT_GREEN if direction == "up" else HIGHLIGHT
        arrow = "↑" if direction == "up" else "↓"
        drift_text = (
            f"{arrow} {abs(delta):.1f} WAR vs "
            f"{drift.get('prev_stage', 'prior')}"
        )
        ax.text(col1_x, chip_y, drift_text,
                ha="left", va="center",
                fontsize=7, color=color, fontweight="bold")
        chip_y -= 0.014
    run_delta = projection.get("run_delta") or {}
    rd = run_delta.get("delta_career_war")
    if rd is not None and abs(rd) >= 0.5:
        rd_color = ACCENT_GREEN if rd > 0 else HIGHLIGHT
        rd_arrow = "↑" if rd > 0 else "↓"
        ax.text(col1_x, chip_y,
                f"{rd_arrow} {abs(rd):.1f} WAR vs last run",
                ha="left", va="center",
                fontsize=7, color=rd_color, fontweight="bold")

    # ---- Column 2: WAR distribution tiles ----
    # Each tile renders a smooth density curve from the comp samples,
    # with white (expected) and gold (if-tier) markers + labels.
    tier_short = {
        "Elite": "Elite", "All-Star": "All-Star", "Starter": "Starter",
        "Platoon-Bench": "Platoon",
    }.get(headline_tier, headline_tier)
    tile_gap = 0.012
    tile_w = (col2_w - tile_gap) / 2
    tile_h = row_h - 0.006
    tile_y = row_y + 0.003

    career_samples = projection.get("career_war_samples")
    peak_samples = projection.get("peak_war_samples")

    for i, (label, samples, exp_val, cond_val, max_scale) in enumerate((
        ("PROJ CAREER WAR", career_samples, career_war, conditional_career, 50.0),
        ("PROJ PEAK WAR",   peak_samples,   peak_war,   conditional_peak,    8.0),
    )):
        tx = col2_x + i * (tile_w + tile_gap)
        tier_name_for_tile = (tier_short
                              if headline_tier not in (None, "Bust", "Unknown")
                              else None)
        _draw_war_distribution(
            ax, tx, tile_y, tile_w, tile_h,
            samples=samples or [],
            expected=exp_val,
            conditional=cond_val if tier_name_for_tile else 0,
            label=label,
            max_scale=max_scale,
            tier_name=tier_name_for_tile,
        )

    return row_y - SECTION_GAP


# =========================================================================
# 3. Stat chips
# =========================================================================
def _draw_chips(ax, y_top, projection, level_label, player_type):
    if player_type == "hitter":
        mv = projection.get("milbe_woba", 0) or 0
        chips = [
            ("MiLBe wOBA", f"{mv:.3f}", ACCENT_GREEN),
            ("K%", f"{(projection.get('k_pct', 0) or 0) * 100:.1f}", TEXT_PRIMARY),
            ("BB%", f"{(projection.get('bb_pct', 0) or 0) * 100:.1f}", TEXT_PRIMARY),
        ]
    else:
        mv = projection.get("milbe_fip", 0) or 0
        chips = [
            ("MiLBe FIP", f"{mv:.2f}", ACCENT_GREEN),
            ("K%", f"{(projection.get('k_pct', 0) or 0) * 100:.1f}", TEXT_PRIMARY),
            ("BB%", f"{(projection.get('bb_pct', 0) or 0) * 100:.1f}", TEXT_PRIMARY),
        ]
    age_vs = projection.get("age_vs_level", 0) or 0
    highest = projection.get("highest_level") or level_label or ""
    if abs(age_vs) >= 0.5 and highest:
        sign = "-" if age_vs < 0 else "+"
        col = ACCENT_GOLD if age_vs < 0 else HIGHLIGHT
        chips.append((f"Age vs {highest}",
                      f"{sign}{abs(age_vs):.1f}y", col))

    chip_h = 0.060
    chip_y = y_top - chip_h
    gap = 0.010
    cw = (CONTENT_W - gap * (len(chips) - 1)) / len(chips)

    for i, (lbl, val, color) in enumerate(chips):
        x = MARGIN_X + i * (cw + gap)
        _rect(ax, x, chip_y, cw, chip_h, face=CHIP_BG, pad=0.004)
        cx = x + cw / 2
        ax.text(cx, chip_y + chip_h * 0.74, lbl,
                ha="center", va="center",
                fontsize=7.5, color=TEXT_MUTED)
        ax.text(cx, chip_y + chip_h * 0.32, val,
                ha="center", va="center",
                fontsize=15, color=color,
                fontweight="bold", family="monospace")

    return chip_y - 0.014


# =========================================================================
# 4. Scouting
# =========================================================================
def _draw_scouting(ax, y_top, data, player_type):
    fg_fv = data.get("fg_fv")
    if fg_fv is None:
        return y_top

    strip_h = 0.070
    strip_y = y_top - strip_h
    _rect(ax, MARGIN_X, strip_y, CONTENT_W, strip_h,
          face=PANEL_BG, pad=0.005)

    fv_color = (ACCENT_GOLD if fg_fv >= 55
                else ACCENT_GREEN if fg_fv >= 45
                else TEXT_SECONDARY)
    fv_cx = MARGIN_X + 0.048
    ax.text(fv_cx, strip_y + strip_h * 0.80, "FV",
            ha="center", va="center",
            fontsize=7.5, color=TEXT_MUTED, fontweight="bold")
    ax.text(fv_cx, strip_y + strip_h * 0.36, f"{int(fg_fv)}",
            ha="center", va="center",
            fontsize=22, color=fv_color, fontweight="bold")

    sep_x = MARGIN_X + 0.095
    ax.plot([sep_x, sep_x],
            [strip_y + 0.010, strip_y + strip_h - 0.010],
            color=DIVIDER, linewidth=1, alpha=0.7)

    if player_type == "hitter":
        grades = [("Hit", data.get("hit_future")),
                  ("Raw", data.get("raw_future")),
                  ("Game", data.get("game_future")),
                  ("Spd", data.get("spd_future")),
                  ("Fld", data.get("fld_future"))]
    else:
        grades = [("FB", data.get("fb_grade")),
                  ("CMD", data.get("cmd_grade"))]
    grades = [g for g in grades if g[1] is not None]

    if grades:
        area_start = sep_x + 0.014
        area_end = 1 - MARGIN_X - 0.010
        spacing = (area_end - area_start) / len(grades)
        for i, (lbl, val) in enumerate(grades):
            gx = area_start + spacing * (i + 0.5)
            gcolor = (ACCENT_GOLD if val >= 60
                      else TEXT_PRIMARY if val >= 50
                      else TEXT_MUTED)
            ax.text(gx, strip_y + strip_h * 0.80, lbl,
                    ha="center", va="center",
                    fontsize=7.5, color=TEXT_MUTED, fontweight="bold")
            ax.text(gx, strip_y + strip_h * 0.36, str(int(val)),
                    ha="center", va="center",
                    fontsize=18, color=gcolor, fontweight="bold")

    return strip_y - 0.015


# =========================================================================
# 5. Tier probability bars
# =========================================================================
def _draw_tier_bars(ax, y_top, tier_probs):
    _section_title(ax, y_top - 0.010, "TIER PROBABILITIES")
    _divider(ax, y_top - 0.020)

    bar_h = 0.023
    gap = 0.008
    label_w = 0.18
    pct_w = 0.060
    bar_x = MARGIN_X + label_w + 0.008
    bar_w = CONTENT_W - label_w - pct_w - 0.016

    cy = y_top - 0.036
    for tier in TIER_DISPLAY_ORDER:
        p = tier_probs.get(tier, 0) or 0
        color = TIER_COLORS[tier]
        ax.text(MARGIN_X + label_w - 0.008, cy - bar_h / 2, tier,
                ha="right", va="center",
                fontsize=10, color=TEXT_PRIMARY, fontweight="bold")
        _rect(ax, bar_x, cy - bar_h, bar_w, bar_h,
              face=CHIP_BG, pad=0.003)
        fill_w = max(bar_w * p, 0.003)
        _rect(ax, bar_x, cy - bar_h, fill_w, bar_h,
              face=color, alpha=0.92, pad=0.003)
        ax.text(bar_x + bar_w + 0.008, cy - bar_h / 2,
                f"{p:.0%}",
                ha="left", va="center",
                fontsize=10.5, color=color,
                fontweight="bold", family="monospace")
        cy -= bar_h + gap

    return cy - 0.004


# =========================================================================
# 6. Odds history
# =========================================================================
def _draw_stacked_bar(ax, x, y, w, h, tier_probs_by_key):
    _rect(ax, x, y, w, h, face=CHIP_BG, pad=0.002)
    vals = [max(tier_probs_by_key.get(TIER_KEY[t], 0) or 0, 0)
            for t in TIER_STACK_ORDER]
    s = sum(vals)
    if s <= 0:
        vals = [1.0] + [0.0] * 4
    else:
        vals = [v / s for v in vals]
    cx = x
    for tier, v in zip(TIER_STACK_ORDER, vals):
        if v <= 0:
            continue
        seg_w = w * v
        _rect(ax, cx, y, seg_w, h,
              face=TIER_COLORS[tier], alpha=0.92, pad=0.001)
        if seg_w >= 0.045:
            ax.text(cx + seg_w / 2, y + h / 2, f"{v:.0%}",
                    ha="center", va="center",
                    fontsize=7, color=TIER_TEXT[tier],
                    fontweight="bold", family="monospace")
        cx += seg_w


def _draw_odds_history(ax, y_top, history):
    _section_title(ax, y_top - 0.010, "ODDS HISTORY")
    _divider(ax, y_top - 0.020)

    if not history:
        ax.text(0.5, y_top - 0.040,
                "insufficient data",
                ha="center", va="center",
                fontsize=8.5, color=TEXT_MUTED, style="italic")
        return y_top - 0.060

    bar_h = 0.024
    gap = 0.008
    label_w = 0.15
    bar_x = MARGIN_X + label_w + 0.008
    bar_w = CONTENT_W - label_w - 0.008

    cy = y_top - 0.036
    for entry in history:
        stage = entry.get("dev_stage", "")
        year = entry.get("year", "")
        level = entry.get("highest_level", "")
        ax.text(MARGIN_X + label_w - 0.006, cy - bar_h * 0.32, stage,
                ha="right", va="center",
                fontsize=8.5, color=TEXT_PRIMARY, fontweight="bold")
        sub = f"{year} · {level}" if year and level else str(year or "")
        if sub:
            ax.text(MARGIN_X + label_w - 0.006, cy - bar_h * 0.85, sub,
                    ha="right", va="center",
                    fontsize=6.5, color=TEXT_MUTED)
        _draw_stacked_bar(ax, bar_x, cy - bar_h, bar_w, bar_h, entry)
        cy -= bar_h + gap

    # Legend
    legend_y = cy - 0.002
    seg = CONTENT_W / len(TIER_STACK_ORDER)
    for i, tier in enumerate(TIER_STACK_ORDER):
        sx = MARGIN_X + seg * i + 0.022
        ax.add_patch(Rectangle(
            (sx, legend_y - 0.005), 0.014, 0.010,
            facecolor=TIER_COLORS[tier], edgecolor="none", alpha=0.92,
        ))
        ax.text(sx + 0.018, legend_y, LEGEND_SHORT[tier],
                ha="left", va="center",
                fontsize=7, color=TEXT_SECONDARY)

    return legend_y - 0.012


# =========================================================================
# Inline sparkline (compact line chart for trajectory)
# =========================================================================
def _draw_inline_sparkline(ax, production, x, y, w, h):
    """Compact line chart of MiLBe stat over years. Centered vertically on y.

    `production` is a list sorted by year with keys `milbe_stat`.
    """
    vals = [p.get("milbe_stat") for p in production
            if p.get("milbe_stat") is not None]
    if len(vals) < 2:
        return
    lo = min(vals)
    hi = max(vals)
    rng = max(hi - lo, 1e-6)
    n = len(vals)
    xs = [x + (i / (n - 1)) * w for i in range(n)]
    ys = [y - h / 2 + ((v - lo) / rng) * h for v in vals]
    ax.plot(xs, ys, color=ACCENT_GREEN, linewidth=1.4, alpha=0.95, zorder=5)
    # End-point markers for first and last year
    ax.scatter([xs[0]], [ys[0]], s=8,
               color=TEXT_MUTED, edgecolors="none", zorder=6)
    ax.scatter([xs[-1]], [ys[-1]], s=10,
               color=ACCENT_GREEN, edgecolors="none", zorder=6)


# =========================================================================
# Combined tier probabilities + odds history
# =========================================================================
def _draw_projection_trajectory(ax, y_top, tier_probs, odds_history):
    """Stacked horizontal bars per dev stage (odds history) with a
    final CURRENT row. Every row uses the same bar height so the chart
    reads as a consistent trajectory. A vertical tier legend sits to
    the LEFT of the bars (replacing the old top-right headline legend).
    """
    _section_title(ax, y_top - 0.010, "PROJECTION TRAJECTORY")
    _divider(ax, y_top - 0.020)

    history = odds_history or []

    bar_h = 0.028
    gap = 0.012

    # New layout: legend in its own column to the LEFT of the stage
    # labels, then bars to the right of the labels.
    legend_col_w = 0.14
    legend_col_x = MARGIN_X + 0.004
    label_w = 0.10
    label_col_x = legend_col_x + legend_col_w
    bar_x = label_col_x + label_w + 0.006
    bar_w = 1 - MARGIN_X - bar_x

    cy = y_top - 0.034

    # All historical rows (including the current one — same styling).
    # The final row uses a green "CURRENT" label; earlier rows use the
    # dev-stage name. Otherwise the visual treatment is identical.
    n = len(history)
    for i, entry in enumerate(history):
        is_current = (i == n - 1)
        stage = entry.get("dev_stage", "")
        year = entry.get("year", "")
        level = entry.get("highest_level", "")

        if is_current:
            label_txt = "CURRENT"
            label_color = ACCENT_GREEN
        else:
            label_txt = stage
            label_color = TEXT_SECONDARY

        # Stage label (right-aligned) + sub-label (year · level)
        label_right = label_col_x + label_w - 0.004
        ax.text(label_right, cy - bar_h * 0.22, label_txt,
                ha="right", va="center",
                fontsize=8, color=label_color, fontweight="bold")
        sub_parts = []
        if year:
            sub_parts.append(str(year))
        if level:
            sub_parts.append(level)
        if is_current and stage:
            sub_parts.insert(0, stage)
        sub = " · ".join(sub_parts)
        if sub:
            ax.text(label_right, cy - bar_h * 0.82, sub,
                    ha="right", va="center",
                    fontsize=6.5, color=TEXT_MUTED)

        _draw_stacked_bar(ax, bar_x, cy - bar_h, bar_w, bar_h, entry)
        cy -= bar_h + gap

    # ---- Vertical legend inside the left column ----
    # One row per tier, centered vertically across the trajectory rows.
    # Rendered from Elite (top) to Bust (bottom).
    # Guard against a short trajectory (e.g. Draft+0-only prospects):
    # without a floor the five tier rows collapse to the same y-coord.
    n_tiers = len(TIER_STACK_ORDER)
    sw_w = 0.014
    sw_h = 0.010
    MIN_ROW_SPACING = 0.022
    legend_top = y_top - 0.030
    legend_bottom = cy + bar_h + gap
    legend_height = legend_top - legend_bottom
    if legend_height < n_tiers * MIN_ROW_SPACING:
        legend_height = n_tiers * MIN_ROW_SPACING
        legend_bottom = legend_top - legend_height
    row_spacing = legend_height / n_tiers
    for i, tier in enumerate(reversed(TIER_STACK_ORDER)):
        lr_y = legend_top - (i + 0.5) * row_spacing
        ax.add_patch(Rectangle(
            (legend_col_x, lr_y - sw_h / 2),
            sw_w, sw_h,
            facecolor=TIER_COLORS[tier], edgecolor="none", alpha=0.92,
        ))
        ax.text(legend_col_x + sw_w + 0.008, lr_y,
                LEGEND_SHORT[tier],
                ha="left", va="center",
                fontsize=7.5, color=TEXT_SECONDARY)

    return cy - SECTION_GAP


# =========================================================================
# 7. Historical comps
# =========================================================================
def _draw_comps(ax, y_top, comps):
    """Top historical comps — name, similarity, career tier, career WAR.

    `comps` is a list of dicts with keys: name, similarity, tier, career_war.
    """
    _section_title(ax, y_top - 0.010, "HISTORICAL COMPS")
    _divider(ax, y_top - 0.020)

    if not comps:
        ax.text(0.5, y_top - 0.040,
                "no comps available",
                ha="center", va="center",
                fontsize=8, color=TEXT_MUTED, style="italic")
        return y_top - 0.055

    # Layout: rank · name · similarity · tier chip · career WAR
    row_h = 0.022
    n = min(len(comps), 3)
    cy = y_top - 0.034

    rank_x = MARGIN_X + 0.020
    name_x = MARGIN_X + 0.045
    sim_x  = 1 - MARGIN_X - 0.280
    tier_x = 1 - MARGIN_X - 0.200
    war_x  = 1 - MARGIN_X - 0.020

    for i, c in enumerate(comps[:n]):
        cname = c.get("name", "—")
        sim = c.get("similarity", 0.0) or 0.0
        tier = c.get("tier", "Bust") or "Bust"
        war = c.get("career_war", 0.0) or 0.0
        tier_color = TIER_COLORS.get(tier, TEXT_SECONDARY)
        tier_label = LEGEND_SHORT.get(tier, tier)

        # rank
        ax.text(rank_x, cy, f"{i + 1}.",
                ha="left", va="center",
                fontsize=8.5, color=TEXT_MUTED, fontweight="bold")
        # name (truncate if long)
        if len(cname) > 22:
            cname = cname[:21] + "…"
        ax.text(name_x, cy, cname,
                ha="left", va="center",
                fontsize=10, color=TEXT_PRIMARY, fontweight="bold")
        # similarity percent
        ax.text(sim_x, cy, f"{sim:.0%} sim",
                ha="right", va="center",
                fontsize=8.5, color=TEXT_SECONDARY, family="monospace")
        # tier chip — small colored rect + label
        chip_w = 0.060
        chip_h = 0.014
        chip_cx = tier_x - chip_w
        _rect(ax, chip_cx, cy - chip_h / 2, chip_w, chip_h,
              face=tier_color, alpha=0.85, pad=0.002)
        ax.text(chip_cx + chip_w / 2, cy, tier_label,
                ha="center", va="center",
                fontsize=7, color=TIER_TEXT.get(tier, "#0b1220"),
                fontweight="bold")
        # career WAR
        ax.text(war_x, cy, f"{war:.1f} WAR",
                ha="right", va="center",
                fontsize=9, color=TEXT_PRIMARY,
                fontweight="bold", family="monospace")
        cy -= row_h

    return cy - SECTION_GAP


# =========================================================================
# 8. Production
# =========================================================================
def _draw_production(ax, y_top, production, player_type,
                     max_rows: int = 5):
    """Production — one row per year, Raw shown as ghost bar and MiLBe
    as filled overlay. Flows from y_top downward; returns the new y."""
    stat_name = "MiLBe wOBA" if player_type == "hitter" else "MiLBe FIP"

    _section_title(ax, y_top - 0.010, "PRODUCTION")
    raw_label = "raw wOBA" if player_type == "hitter" else "raw FIP"
    sub = f"year-by-year · ghost bar = {raw_label}, filled bar = MLB-equivalent"
    ax.text(0.5, y_top - 0.022, sub,
            ha="center", va="center",
            fontsize=7, color=TEXT_MUTED, style="italic")
    _divider(ax, y_top - 0.031)

    # Right-aligned legend on its own line — swatch then text, left-to-right
    lg_y = y_top - 0.040
    sw_w, sw_h = 0.011, 0.010
    gap_sw_txt = 0.005
    gap_entry = 0.022
    entries = [
        (TEXT_SECONDARY, 0.45, "Raw", TEXT_SECONDARY, False),
        (ACCENT_GREEN, 0.92, stat_name, ACCENT_GREEN, True),
    ]
    def _w(txt): return 0.0052 * len(txt)
    total_w = sum(sw_w + gap_sw_txt + _w(t) for _, _, t, _, _ in entries) \
              + gap_entry * (len(entries) - 1)
    cx = 1 - MARGIN_X - 0.012 - total_w
    for face, alpha, label, col, bold in entries:
        ax.add_patch(Rectangle(
            (cx, lg_y - sw_h / 2), sw_w, sw_h,
            facecolor=face, edgecolor="none", alpha=alpha,
        ))
        ax.text(cx + sw_w + gap_sw_txt, lg_y, label,
                ha="left", va="center", fontsize=7, color=col,
                fontweight="bold" if bold else "normal")
        cx += sw_w + gap_sw_txt + _w(label) + gap_entry

    avail_top = y_top - 0.050

    if not production:
        ax.text(0.5, avail_top - 0.020,
                "no production data",
                ha="center", va="center",
                fontsize=8.5, color=TEXT_MUTED, style="italic")
        return avail_top - 0.040

    # One row per year, matched to the trajectory bars (bar_h 0.028,
    # gap 0.012). Cap at `max_rows` most-recent seasons.
    bar_h = 0.028
    row_gap = 0.012
    row_h = bar_h + row_gap
    production = sorted(production, key=lambda r: r["year"])[-max_rows:]

    label_w = 0.26
    value_w = 0.080
    bar_x = MARGIN_X + label_w
    bar_w = CONTENT_W - label_w - value_w

    all_vals = ([p.get("raw_stat") or 0 for p in production] +
                [p.get("milbe_stat") or 0 for p in production])
    max_val = max(all_vals + [0.001])
    fmt = ".3f" if player_type == "hitter" else ".2f"

    cy = avail_top
    for entry in production:
        year = entry["year"]
        level = entry.get("level") or ""
        league = (entry.get("league") or "").replace(" League", "")
        center_y = cy - row_h / 2

        # Left label column: year + "level · league" with clear spacing
        ax.text(MARGIN_X + 0.020, center_y, str(year),
                ha="left", va="center",
                fontsize=10, color=TEXT_PRIMARY, fontweight="bold")
        sub_text = ""
        if level and league:
            sub_text = f"{level} · {league}"
        elif level or league:
            sub_text = level or league
        if sub_text:
            if len(sub_text) > 18:
                sub_text = sub_text[:17] + "…"
            ax.text(MARGIN_X + 0.100, center_y, sub_text,
                    ha="left", va="center",
                    fontsize=7.5, color=TEXT_MUTED)

        # Single bar row: raw as ghost track, MiLBe as filled overlay.
        raw = entry.get("raw_stat", 0) or 0
        ml = entry.get("milbe_stat", 0) or 0
        raw_frac = max(0.0, min(1.0, raw / max_val)) if max_val > 0 else 0
        ml_frac = max(0.0, min(1.0, ml / max_val)) if max_val > 0 else 0

        by = center_y - bar_h / 2
        _rect(ax, bar_x, by, bar_w, bar_h, face=CHIP_BG, pad=0.002)
        if raw_frac > 0:
            _rect(ax, bar_x, by, bar_w * raw_frac, bar_h,
                  face=TEXT_SECONDARY, alpha=0.40, pad=0.002)
        if ml_frac > 0:
            _rect(ax, bar_x, by, bar_w * ml_frac, bar_h,
                  face=ACCENT_GREEN, alpha=0.92, pad=0.002)

        # Right values: MiLBe (prominent) on top, Raw (muted) directly
        # below. Offsets are ±0.33·bar_h so the two texts sit inside the
        # row with no within-row overlap and no bleed into the next row.
        vx = bar_x + bar_w + 0.008
        ax.text(vx, center_y + bar_h * 0.33, f"{ml:{fmt}}",
                ha="left", va="center",
                fontsize=8.5, color=ACCENT_GREEN,
                fontweight="bold", family="monospace")
        ax.text(vx, center_y - bar_h * 0.33, f"{raw:{fmt}}",
                ha="left", va="center",
                fontsize=7, color=TEXT_MUTED, family="monospace")

        cy -= row_h

    return cy - SECTION_GAP


# =========================================================================
# Compact helpers (used by square + landscape renderers)
# =========================================================================
def _draw_headline_compact(ax, y_top, projection):
    """Headline + WAR tiles in one compact stack — narrower than full portrait."""
    headline = projection.get("headline") or "Unknown"
    headline_tier = (projection.get("headline_tier")
                     or projection.get("role_tier", "Unknown"))
    career_war = projection.get("projected_career_war", 0) or 0
    peak_war = projection.get("projected_peak_war", 0) or 0
    n_comps = projection.get("n_comps_used", 0)
    conf = projection.get("comp_confidence")

    _section_title(ax, y_top - 0.010, "CURRENT PROJECTION")
    hl_fs = _fit_font(headline, CONTENT_W - 0.04,
                      (26, 22, 20, 18, 16, 14))
    ax.text(0.5, y_top - 0.040, headline,
            ha="center", va="center",
            fontsize=hl_fs, color=TIER_COLORS.get(headline_tier, TEXT_PRIMARY),
            fontweight="bold")
    sub = f"weighted avg of {n_comps} similar historical prospects"
    if conf:
        sub += f"  ·  comp fit: {conf}"
    ax.text(0.5, y_top - 0.062, sub,
            ha="center", va="center",
            fontsize=7, color=TEXT_MUTED, style="italic")

    tile_h = 0.056
    tile_w = 0.20
    gap = 0.016
    total = tile_w * 2 + gap
    start = (1 - total) / 2
    tiles_y = y_top - 0.084
    for i, (label, value) in enumerate((
        ("PROJ CAREER WAR", f"{career_war:.1f}"),
        ("PROJ PEAK WAR",   f"{peak_war:.1f}"),
    )):
        tx = start + i * (tile_w + gap)
        ty = tiles_y - tile_h
        _rect(ax, tx, ty, tile_w, tile_h, face=CHIP_BG, pad=0.005)
        cx = tx + tile_w / 2
        ax.text(cx, ty + tile_h * 0.62, value,
                ha="center", va="center",
                fontsize=18, color=TEXT_PRIMARY,
                fontweight="bold", family="monospace")
        ax.text(cx, ty + tile_h * 0.20, label,
                ha="center", va="center",
                fontsize=6, color=TEXT_MUTED, fontweight="bold")
    return tiles_y - tile_h - 0.012


def _draw_chips_row(ax, y_top, projection, player_type,
                    x_left=None, x_right=None, chip_h=0.060):
    """Stat chips confined to a horizontal band."""
    if x_left is None:
        x_left = MARGIN_X
    if x_right is None:
        x_right = 1 - MARGIN_X
    width = x_right - x_left

    if player_type == "hitter":
        mv = projection.get("milbe_woba", 0) or 0
        chips = [
            ("MiLBe wOBA", f"{mv:.3f}", ACCENT_GREEN),
            ("K%",  f"{(projection.get('k_pct', 0) or 0) * 100:.1f}", TEXT_PRIMARY),
            ("BB%", f"{(projection.get('bb_pct', 0) or 0) * 100:.1f}", TEXT_PRIMARY),
        ]
    else:
        mv = projection.get("milbe_fip", 0) or 0
        chips = [
            ("MiLBe FIP", f"{mv:.2f}", ACCENT_GREEN),
            ("K%",  f"{(projection.get('k_pct', 0) or 0) * 100:.1f}", TEXT_PRIMARY),
            ("BB%", f"{(projection.get('bb_pct', 0) or 0) * 100:.1f}", TEXT_PRIMARY),
        ]
    age_vs = projection.get("age_vs_level", 0) or 0
    highest = projection.get("highest_level") or ""
    if abs(age_vs) >= 0.5 and highest:
        sign = "-" if age_vs < 0 else "+"
        col = ACCENT_GOLD if age_vs < 0 else HIGHLIGHT
        chips.append((f"Age vs {highest}",
                      f"{sign}{abs(age_vs):.1f}y", col))

    chip_y = y_top - chip_h
    gap = 0.008
    cw = (width - gap * (len(chips) - 1)) / len(chips)

    for i, (lbl, val, color) in enumerate(chips):
        x = x_left + i * (cw + gap)
        _rect(ax, x, chip_y, cw, chip_h, face=CHIP_BG, pad=0.004)
        cx = x + cw / 2
        ax.text(cx, chip_y + chip_h * 0.74, lbl,
                ha="center", va="center",
                fontsize=6.5, color=TEXT_MUTED)
        ax.text(cx, chip_y + chip_h * 0.32, val,
                ha="center", va="center",
                fontsize=13, color=color,
                fontweight="bold", family="monospace")
    return chip_y - 0.010


def _draw_tier_bars_compact(ax, y_top, tier_probs,
                            x_left=None, x_right=None,
                            bar_h=0.023, gap=0.008,
                            label_w=0.18, pct_w=0.060,
                            title_size=8):
    if x_left is None:
        x_left = MARGIN_X
    if x_right is None:
        x_right = 1 - MARGIN_X
    width = x_right - x_left

    ax.text((x_left + x_right) / 2, y_top - 0.012, "TIER PROBABILITIES",
            ha="center", va="center",
            fontsize=title_size, color=TEXT_SECONDARY, fontweight="bold")
    ax.plot([x_left + 0.015, x_right - 0.015], [y_top - 0.020, y_top - 0.020],
            color=DIVIDER, linewidth=0.7, alpha=0.5)

    bar_x = x_left + label_w + 0.008
    bar_w = width - label_w - pct_w - 0.016

    cy = y_top - 0.036
    for tier in TIER_DISPLAY_ORDER:
        p = tier_probs.get(tier, 0) or 0
        color = TIER_COLORS[tier]
        # Compact rows use shorter labels ("Platoon" vs "Platoon-Bench")
        label = LEGEND_SHORT.get(tier, tier)
        ax.text(x_left + label_w - 0.008, cy - bar_h / 2, label,
                ha="right", va="center",
                fontsize=9, color=TEXT_PRIMARY, fontweight="bold")
        _rect(ax, bar_x, cy - bar_h, bar_w, bar_h,
              face=CHIP_BG, pad=0.003)
        fill_w = max(bar_w * p, 0.003)
        _rect(ax, bar_x, cy - bar_h, fill_w, bar_h,
              face=color, alpha=0.92, pad=0.003)
        ax.text(bar_x + bar_w + 0.008, cy - bar_h / 2,
                f"{p:.0%}",
                ha="left", va="center",
                fontsize=9, color=color,
                fontweight="bold", family="monospace")
        cy -= bar_h + gap
    return cy - 0.004


def _draw_odds_history_compact(ax, y_top, history,
                               x_left=None, x_right=None):
    if x_left is None:
        x_left = MARGIN_X
    if x_right is None:
        x_right = 1 - MARGIN_X
    width = x_right - x_left

    ax.text((x_left + x_right) / 2, y_top - 0.012, "ODDS HISTORY",
            ha="center", va="center",
            fontsize=8, color=TEXT_SECONDARY, fontweight="bold")
    ax.plot([x_left + 0.015, x_right - 0.015], [y_top - 0.020, y_top - 0.020],
            color=DIVIDER, linewidth=0.7, alpha=0.5)

    if not history:
        ax.text((x_left + x_right) / 2, y_top - 0.040,
                "insufficient data",
                ha="center", va="center",
                fontsize=7.5, color=TEXT_MUTED, style="italic")
        return y_top - 0.055

    bar_h = 0.022
    gap = 0.006
    label_w = 0.10
    bar_x = x_left + label_w + 0.004
    bar_w = width - label_w - 0.004

    cy = y_top - 0.033
    for entry in history:
        stage = entry.get("dev_stage", "")
        ax.text(x_left + label_w - 0.004, cy - bar_h * 0.50, stage,
                ha="right", va="center",
                fontsize=7.5, color=TEXT_PRIMARY, fontweight="bold")
        _draw_stacked_bar(ax, bar_x, cy - bar_h, bar_w, bar_h, entry)
        cy -= bar_h + gap
    return cy - 0.006


def _draw_comps_compact(ax, y_top, comps,
                        x_left=None, x_right=None):
    """Compact comps: name | similarity% | tier dot | WAR, fixed columns.

    Column layout (right-to-left so WAR is flush-right):
      WAR      — right-aligned at x_right - 0.006
      tier dot — at WAR_left - 0.018
      sim%     — right-aligned at tier_dot_x - 0.012
      name     — left-aligned at x_left + 0.012, truncated to fit the gap
    """
    if x_left is None:
        x_left = MARGIN_X
    if x_right is None:
        x_right = 1 - MARGIN_X

    ax.text((x_left + x_right) / 2, y_top - 0.012, "HISTORICAL COMPS",
            ha="center", va="center",
            fontsize=8, color=TEXT_SECONDARY, fontweight="bold")
    ax.plot([x_left + 0.015, x_right - 0.015], [y_top - 0.020, y_top - 0.020],
            color=DIVIDER, linewidth=0.7, alpha=0.5)

    if not comps:
        ax.text((x_left + x_right) / 2, y_top - 0.040,
                "no comps available",
                ha="center", va="center",
                fontsize=7.5, color=TEXT_MUTED, style="italic")
        return y_top - 0.055

    # Fixed right-aligned columns
    war_right = x_right - 0.006          # "6.9 WAR" right edge
    war_width = 0.058                    # approx text width
    dot_x     = war_right - war_width - 0.010
    sim_right = dot_x - 0.008
    sim_width = 0.026
    name_left = x_left + 0.012
    name_max_right = sim_right - sim_width - 0.010

    row_h = 0.020
    cy = y_top - 0.034
    for i, c in enumerate(comps[:3]):
        cname = c.get("name", "—")
        sim = c.get("similarity", 0.0) or 0.0
        tier = c.get("tier", "Bust") or "Bust"
        war = c.get("career_war", 0.0) or 0.0
        tier_color = TIER_COLORS.get(tier, TEXT_SECONDARY)

        # Truncate name to fit name column
        prefix = f"{i + 1}. "
        max_chars = int((name_max_right - name_left) / 0.0065)
        txt = prefix + cname
        if len(txt) > max_chars:
            txt = txt[:max(max_chars - 1, 4)] + "…"
        ax.text(name_left, cy, txt,
                ha="left", va="center",
                fontsize=8, color=TEXT_PRIMARY, fontweight="bold")
        # sim%
        ax.text(sim_right, cy, f"{sim:.0%}",
                ha="right", va="center",
                fontsize=7.5, color=TEXT_SECONDARY, family="monospace")
        # tier dot
        ax.scatter([dot_x], [cy], s=22,
                   color=tier_color, edgecolors="none", zorder=5)
        # WAR
        ax.text(war_right, cy, f"{war:.1f} WAR",
                ha="right", va="center",
                fontsize=7.5, color=TEXT_PRIMARY,
                fontweight="bold", family="monospace")
        cy -= row_h
    return cy - 0.004


def _draw_production_compact(ax, y_top, production, player_type,
                             x_left=None, x_right=None, y_bot=0.05):
    """Last-N years production — single row per year, bar + values, compact."""
    if x_left is None:
        x_left = MARGIN_X
    if x_right is None:
        x_right = 1 - MARGIN_X

    stat_name = "MiLBe wOBA" if player_type == "hitter" else "MiLBe FIP"
    ax.text((x_left + x_right) / 2, y_top - 0.012, "PRODUCTION",
            ha="center", va="center",
            fontsize=8, color=TEXT_SECONDARY, fontweight="bold")

    # Centered swatch legend in place of the bare stat-name subtitle —
    # ghost (raw) on the left, filled (MLB-equivalent) on the right.
    # Same vertical footprint as the old subtitle line; signals what
    # both bar layers represent without adding a row.
    sw_w, sw_h = 0.009, 0.008
    gap_sw_txt = 0.004
    gap_entry = 0.014
    entries = [
        (TEXT_SECONDARY, 0.45, "Raw", TEXT_SECONDARY, False),
        (ACCENT_GREEN, 0.92, stat_name, ACCENT_GREEN, True),
    ]
    def _w(txt): return 0.0044 * len(txt)
    total_w = sum(sw_w + gap_sw_txt + _w(t) for _, _, t, _, _ in entries) \
              + gap_entry
    cx = (x_left + x_right) / 2 - total_w / 2
    lg_y = y_top - 0.025
    for face, alpha, label, col, bold in entries:
        ax.add_patch(Rectangle(
            (cx, lg_y - sw_h / 2), sw_w, sw_h,
            facecolor=face, edgecolor="none", alpha=alpha,
        ))
        ax.text(cx + sw_w + gap_sw_txt, lg_y, label,
                ha="left", va="center", fontsize=6.5, color=col,
                fontweight="bold" if bold else "normal")
        cx += sw_w + gap_sw_txt + _w(label) + gap_entry

    ax.plot([x_left + 0.015, x_right - 0.015], [y_top - 0.033, y_top - 0.033],
            color=DIVIDER, linewidth=0.7, alpha=0.5)

    if not production:
        ax.text((x_left + x_right) / 2, y_top - 0.055,
                "no production data",
                ha="center", va="center",
                fontsize=7.5, color=TEXT_MUTED, style="italic")
        return

    avail_top = y_top - 0.045
    avail_h = avail_top - y_bot
    n = len(production)
    row_h = min(0.030, max(0.018, avail_h / max(n, 1)))
    bar_h = row_h * 0.52

    # Label column: year (bold) + level (muted) — with 0.010 padding before bar
    label_w = 0.100
    value_w = 0.060
    bar_x = x_left + label_w
    bar_w = x_right - x_left - label_w - value_w

    all_vals = ([p.get("raw_stat") or 0 for p in production] +
                [p.get("milbe_stat") or 0 for p in production])
    max_val = max(all_vals + [0.001])
    fmt = ".3f" if player_type == "hitter" else ".2f"

    cy = avail_top
    for entry in production:
        year = entry["year"]
        level = entry.get("level") or ""
        ml = entry.get("milbe_stat", 0) or 0
        raw = entry.get("raw_stat", 0) or 0
        raw_frac = max(0.0, min(1.0, raw / max_val)) if max_val > 0 else 0
        ml_frac = max(0.0, min(1.0, ml / max_val)) if max_val > 0 else 0
        center_y = cy - row_h / 2
        # Year (bold) and level (muted) as two aligned segments. "2024" at
        # fontsize 7.5 bold renders ~0.035 wide, so level starts well after.
        ax.text(x_left + 0.006, center_y, str(year),
                ha="left", va="center",
                fontsize=7.5, color=TEXT_PRIMARY, fontweight="bold")
        if level:
            ax.text(x_left + 0.048, center_y, level,
                    ha="left", va="center",
                    fontsize=7, color=TEXT_MUTED)
        # Bar
        by = center_y - bar_h / 2
        _rect(ax, bar_x, by, bar_w, bar_h, face=CHIP_BG, pad=0.002)
        if raw_frac > 0:
            _rect(ax, bar_x, by, bar_w * raw_frac, bar_h,
                  face=TEXT_SECONDARY, alpha=0.40, pad=0.002)
        if ml_frac > 0:
            _rect(ax, bar_x, by, bar_w * ml_frac, bar_h,
                  face=ACCENT_GREEN, alpha=0.92, pad=0.002)
        # Right value (MiLBe only, to save space)
        ax.text(x_right - 0.006, center_y, f"{ml:{fmt}}",
                ha="right", va="center",
                fontsize=8, color=ACCENT_GREEN,
                fontweight="bold", family="monospace")
        cy -= row_h


# =========================================================================
# Alternate format renderers (square + landscape)
# =========================================================================
def _render_square(ax, player_data, projection, tier_probs, comps,
                   odds_history, production, footer_top, player_type):
    """1080x1080 square — every section from the portrait, slightly compressed.

    Layout:
      Bio (full width, compact)
      Headline + WAR tiles (full width)
      Stat chips (full width)
      LEFT column:           RIGHT column:
        Tier probability       Odds history
        bars (5)               Comps (3)
                               Production (last 2 yrs)
    """
    y = 0.976
    y = _draw_bio(ax, y, player_data)
    y = _draw_headline_compact(ax, y, projection)
    y = _draw_chips(ax, y, projection,
                    player_data.get("level", ""), player_type)

    # Two-column split for the rest
    split_x = 0.50
    # Left column: tier bars
    _draw_tier_bars_compact(
        ax, y, tier_probs,
        x_left=MARGIN_X, x_right=split_x - 0.010,
    )

    # Right column: odds history + comps + production summary
    ry = y
    ry = _draw_odds_history_compact(
        ax, ry, odds_history or [],
        x_left=split_x + 0.010, x_right=1 - MARGIN_X,
    )
    ry = _draw_comps_compact(
        ax, ry, (comps or [])[:3],
        x_left=split_x + 0.010, x_right=1 - MARGIN_X,
    )
    _draw_production_compact(
        ax, ry, (production or [])[-3:], player_type,
        x_left=split_x + 0.010, x_right=1 - MARGIN_X,
        y_bot=footer_top,
    )


def _render_landscape(ax, player_data, projection, tier_probs, comps,
                      odds_history, production, footer_top, player_type):
    """1200x675 landscape — all sections in a 3-column grid below a bio band.

    Layout (landscape is short, so layout is dense):
      Top band (12%): bio (name, pos, org, MLB debut)
      Below, 3 columns:
        Left:   Headline + WAR tiles + chips (stacked)
        Middle: Tier probability bars (5)
        Right:  Odds history + Comps + Production sparkline
    """
    # -------- Top band: bio --------
    band_h = 0.18
    band_y = 1 - band_h - 0.015
    _rect(ax, 0.018, band_y, 0.964, band_h,
          face=ACCENT_BAND, pad=0.006)

    name = player_data.get("name", "Unknown")
    position = player_data.get("position", "?")
    age = player_data.get("age", "?")
    org = player_data.get("org") or player_data.get("team") or ""
    level = player_data.get("level", "")
    height_in = player_data.get("height_inches")
    weight_lb = player_data.get("weight_lbs")
    mlb_debut = player_data.get("mlb_debut_year")
    mlb_usage = player_data.get("mlb_usage")
    draft_year = player_data.get("draft_year")
    is_international = player_data.get("is_international")

    lx = 0.030
    rx = 0.970
    name_fs = _fit_font(name, 0.55, (22, 20, 18, 16), char_scale=0.009)
    ax.text(lx, 1 - 0.04, name, ha="left", va="center",
            fontsize=name_fs, color=TEXT_PRIMARY, fontweight="bold")
    ax.text(rx, 1 - 0.04, f"{position} · Age {age}",
            ha="right", va="center", fontsize=11, color=TEXT_SECONDARY)

    sub_parts = []
    if org:
        sub_parts.append(org)
    if level:
        sub_parts.append(level)
    ax.text(lx, 1 - 0.088, "  ·  ".join(sub_parts) or "—",
            ha="left", va="center", fontsize=10, color=TEXT_SECONDARY)

    phys = []
    if height_in:
        ft, inch = int(height_in) // 12, int(height_in) % 12
        phys.append(f"{ft}'{inch}\"")
    if weight_lb:
        phys.append(f"{int(weight_lb)} lb")
    if phys:
        ax.text(rx, 1 - 0.088, " · ".join(phys),
                ha="right", va="center", fontsize=9, color=TEXT_SECONDARY)

    bio_bits = []
    if is_international:
        bio_bits.append("International signing")
    elif draft_year:
        bio_bits.append(f"Draft {draft_year}")
    if bio_bits:
        ax.text(lx, 1 - 0.132, "  ·  ".join(bio_bits),
                ha="left", va="center", fontsize=8.5, color=TEXT_MUTED)
    if mlb_debut:
        debut_txt = f"MLB debut {mlb_debut}"
        if mlb_usage:
            debut_txt += f" · {mlb_usage}"
        ax.text(rx, 1 - 0.132, debut_txt,
                ha="right", va="center",
                fontsize=8.5, color=ACCENT_GREEN, fontweight="bold")

    # -------- Three columns below the bio --------
    content_top = band_y - 0.008
    content_bot = footer_top + 0.005
    # Column boundaries
    col1_l, col1_r = 0.025, 0.345
    col2_l, col2_r = 0.360, 0.655
    col3_l, col3_r = 0.670, 0.975

    # ---- Column 1: Headline + WAR + chips ----
    cy1 = content_top
    hl_text = projection.get("headline") or "Unknown"
    tier = projection.get("headline_tier") or "Unknown"
    career_war = projection.get("projected_career_war", 0) or 0
    peak_war = projection.get("projected_peak_war", 0) or 0
    n_comps = projection.get("n_comps_used", 0)
    conf = projection.get("comp_confidence")

    ax.text((col1_l + col1_r) / 2, cy1 - 0.020, "CURRENT PROJECTION",
            ha="center", va="center",
            fontsize=8, color=TEXT_SECONDARY, fontweight="bold")
    hl_fs = _fit_font(hl_text, col1_r - col1_l,
                      (22, 20, 18, 16, 14), char_scale=0.0104)
    ax.text((col1_l + col1_r) / 2, cy1 - 0.070, hl_text,
            ha="center", va="center",
            fontsize=hl_fs, color=TIER_COLORS.get(tier, TEXT_PRIMARY),
            fontweight="bold")
    sub = f"{n_comps} comps"
    if conf:
        sub += f" · fit: {conf}"
    ax.text((col1_l + col1_r) / 2, cy1 - 0.110, sub,
            ha="center", va="center",
            fontsize=7.5, color=TEXT_MUTED, style="italic")

    # WAR tiles side-by-side
    tiles_y = cy1 - 0.160
    tile_h = 0.100
    tile_w = (col1_r - col1_l - 0.025) / 2
    for i, (label, val) in enumerate([
        ("PROJ CAREER WAR", f"{career_war:.1f}"),
        ("PROJ PEAK WAR",   f"{peak_war:.1f}"),
    ]):
        tx = col1_l + i * (tile_w + 0.025)
        _rect(ax, tx, tiles_y - tile_h, tile_w, tile_h,
              face=CHIP_BG, pad=0.004)
        cx = tx + tile_w / 2
        ax.text(cx, tiles_y - tile_h * 0.42, val,
                ha="center", va="center",
                fontsize=20, color=TEXT_PRIMARY,
                fontweight="bold", family="monospace")
        ax.text(cx, tiles_y - tile_h * 0.80, label,
                ha="center", va="center",
                fontsize=6, color=TEXT_MUTED, fontweight="bold")

    # Chips row (4 chips in the column)
    chips_y = tiles_y - tile_h - 0.030
    chip_h = 0.085
    _draw_chips_row(ax, chips_y, projection, player_type,
                    x_left=col1_l, x_right=col1_r, chip_h=chip_h)

    # ---- Column 2: Tier probability bars ----
    _draw_tier_bars_compact(
        ax, content_top, tier_probs,
        x_left=col2_l, x_right=col2_r, bar_h=0.048, gap=0.012,
        label_w=0.11, title_size=8,
    )

    # ---- Column 3: Odds history + Comps + Production sparkline ----
    cy3 = content_top
    cy3 = _draw_odds_history_compact(
        ax, cy3, odds_history or [],
        x_left=col3_l, x_right=col3_r,
    )
    cy3 = _draw_comps_compact(
        ax, cy3, (comps or [])[:3],
        x_left=col3_l, x_right=col3_r,
    )
    _draw_production_compact(
        ax, cy3, (production or [])[-3:], player_type,
        x_left=col3_l, x_right=col3_r,
        y_bot=content_bot,
    )
    # Footer is drawn by the main renderer.


# =========================================================================
# Card renderer
# =========================================================================
def render_prospect_card(
    player_data: dict,
    projection: dict,
    odds_history: list[dict] | None = None,
    production: list[dict] | None = None,
    comps: list[dict] | None = None,
    output_path: Path | str | None = None,
    model_version: str = "v2.0",
    card_format: str = "portrait",
) -> Path:
    """Render a prospect card.

    `card_format` controls the image aspect: "portrait" (1080x1920, default,
    X-friendly), "square" (1080x1080, Instagram), or "landscape" (1200x675,
    Twitter-header size). Only portrait shows every section; square/landscape
    drop the production and odds-history detail to keep things legible.
    """
    # Normalize tier probabilities
    tp_in = projection.get("tier_probs") or {}
    tier_probs = {}
    for t in TIER_DISPLAY_ORDER:
        tier_probs[t] = tp_in.get(t, projection.get(TIER_KEY[t], 0) or 0) or 0

    _apply_card_typography()

    name = player_data.get("name", "Unknown")
    player_type = player_data.get("player_type", "hitter")

    # Dimensions per format
    if card_format == "square":
        fig_w, fig_h = 7.2, 7.2  # 1080x1080
    elif card_format == "landscape":
        fig_w, fig_h = 8.0, 4.5  # 1200x675
    else:
        fig_w, fig_h = FIG_W_IN, FIG_H_IN  # portrait 1080x1920

    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h), dpi=DPI)
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # Remove matplotlib default margins so the card fills the image
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    # Card frame — fills nearly the entire figure to eliminate dead space
    _rect(ax, 0.006, 0.006, 0.988, 0.988,
          face=CARD_BG, edge=ACCENT_BAND, pad=0.008)

    # Footer position (pinned)
    footer_y = 0.022
    footer_top = footer_y + 0.022  # top edge of footer text

    # y-cursor starts at top
    y = 0.982

    if card_format == "landscape":
        _render_landscape(ax, player_data, projection, tier_probs,
                          comps or [], odds_history or [],
                          production or [], footer_top, player_type)
    elif card_format == "square":
        _render_square(ax, player_data, projection, tier_probs,
                       comps or [], odds_history or [],
                       production or [], footer_top, player_type)
    else:
        # Full portrait: every section
        y = _draw_bio(ax, y, player_data, fig=fig)
        y = _draw_headline(ax, y, projection)
        # Stat chips (MiLBe, K%, BB%, Age vs level) intentionally removed —
        # the WAR tiles + tier legend in the headline row carry the summary.
        y = _draw_projection_trajectory(ax, y, tier_probs,
                                         odds_history or [])
        # Production first (fixed-height), then historical comps last —
        # comps is the most "summary" section so it's last before the footer.
        y = _draw_production(ax, y, production or [], player_type)
        _draw_comps(ax, y, comps or [])

    # Footer
    try:
        from diamond_projections.model import model_version_hash
        mv_hash = model_version_hash(player_type)
        footer_left = f"Model {model_version} · {mv_hash}"
    except Exception:
        footer_left = f"Model {model_version}"
    ax.text(MARGIN_X + 0.008, footer_y, footer_left,
            ha="left", va="center",
            fontsize=7.5, color=TEXT_MUTED)
    ax.text(0.5, footer_y, "Diamond Projections",
            ha="center", va="center",
            fontsize=9.5, color=HIGHLIGHT, fontweight="bold")
    ax.text(1 - MARGIN_X - 0.008, footer_y,
            f"Updated {date.today().isoformat()}",
            ha="right", va="center",
            fontsize=7.5, color=TEXT_MUTED)

    # Save
    if output_path is None:
        cards_dir = DATA_DIR / "cards"
        cards_dir.mkdir(parents=True, exist_ok=True)
        safe = name.replace(" ", "_").replace("/", "_").lower()
        output_path = cards_dir / f"{safe}.png"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output_path, dpi=DPI, facecolor=fig.get_facecolor())
    plt.close(fig)

    logger.info("Saved prospect card to %s", output_path)
    return output_path
