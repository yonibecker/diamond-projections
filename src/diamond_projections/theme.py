"""Global Streamlit styling for Diamond Projections.

Centralised so every page (``app.py`` plus any direct ``/rankings`` etc.
deep-link that bypasses ``app.py`` on Streamlit Cloud's MPA-v1 routing)
can call :func:`inject_theme` and get the same look.

Palette is keyed to the logo (mint diamond ``#5EEDB8`` + gold arrow
``#FFAA00``). The mint→blue gradient is used for data values; the
mint→gold gradient is reserved for brand-level accents (page title,
top-tier headline chip).
"""

from __future__ import annotations

import streamlit as st


# Single canonical palette dict — exported so other modules (cards,
# chart helpers) can reference the same colors instead of redefining.
PALETTE = {
    "bg":              "#0B0F1A",
    "surface":         "#141B2D",
    "surface_alt":     "#1C2336",
    "border":          "#252D44",
    "border_strong":   "#364056",
    "text":            "#F8FAFC",
    "text_muted":      "#94A3B8",
    "text_dim":        "#64748B",
    "mint":            "#5EEDB8",
    "mint_dark":       "#3DD9A0",
    "gold":            "#FFD700",
    "gold_dark":       "#FFAA00",
    "blue":            "#7AA2F7",
    "orange":          "#FF8C42",
    "red":             "#FF6B7A",
    "slate":           "#9AA7BE",
}


_CSS = f"""
<style>
:root {{
  --dp-bg: {PALETTE["bg"]};
  --dp-surface: {PALETTE["surface"]};
  --dp-surface-alt: {PALETTE["surface_alt"]};
  --dp-border: {PALETTE["border"]};
  --dp-border-strong: {PALETTE["border_strong"]};
  --dp-text: {PALETTE["text"]};
  --dp-text-muted: {PALETTE["text_muted"]};
  --dp-text-dim: {PALETTE["text_dim"]};
  --dp-mint: {PALETTE["mint"]};
  --dp-gold: {PALETTE["gold"]};
  --dp-blue: {PALETTE["blue"]};
}}

/* Use the full viewport — Streamlit's default 736px max-width on the
   main block looks cramped on modern monitors. Side padding stays so
   content doesn't hug the screen edge. */
.main .block-container, [data-testid="stMainBlockContainer"] {{
  max-width: 100% !important;
  padding-left: 32px !important;
  padding-right: 32px !important;
  padding-top: 1.5rem !important;
}}

/* Smooth out heading typography across the app */
h1, h2, h3, h4, h5 {{
  letter-spacing: -0.01em !important;
}}

/* ---- Metric tiles: bordered card with gradient value ---- */
[data-testid="stMetric"] {{
  background: linear-gradient(135deg, var(--dp-surface-alt) 0%, var(--dp-surface) 100%);
  border: 1px solid var(--dp-border);
  border-radius: 10px;
  padding: 12px 14px;
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.03), 0 1px 2px rgba(0,0,0,0.3);
  transition: border-color 0.15s ease, transform 0.15s ease;
}}
[data-testid="stMetric"]:hover {{
  border-color: var(--dp-border-strong);
}}
[data-testid="stMetricLabel"] {{
  font-size: 11px !important;
  font-weight: 600 !important;
  letter-spacing: 0.06em !important;
  text-transform: uppercase !important;
  color: var(--dp-text-muted) !important;
}}
[data-testid="stMetricValue"] {{
  font-size: 28px !important;
  font-weight: 700 !important;
  background: linear-gradient(135deg, var(--dp-mint) 0%, var(--dp-blue) 100%);
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
  font-feature-settings: "tnum";
  letter-spacing: -0.02em;
}}

/* ---- Bordered containers (st.container(border=True)) ---- */
[data-testid="stVerticalBlockBorderWrapper"] {{
  background: var(--dp-surface);
  border: 1px solid var(--dp-border) !important;
  border-radius: 12px !important;
  box-shadow: 0 1px 0 rgba(255,255,255,0.03), 0 8px 24px rgba(0,0,0,0.25);
  padding: 18px !important;
  transition: border-color 0.15s ease;
}}
[data-testid="stVerticalBlockBorderWrapper"]:hover {{
  border-color: var(--dp-border-strong) !important;
}}

/* ---- Tabs: pill-style ---- */
[data-testid="stTabs"] [role="tablist"] {{
  background: var(--dp-bg);
  border: 1px solid var(--dp-border);
  border-radius: 10px;
  padding: 4px;
  gap: 2px;
}}
[data-testid="stTabs"] [role="tab"] {{
  background: transparent !important;
  border-radius: 7px !important;
  padding: 6px 14px !important;
  color: var(--dp-text-muted) !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  border: none !important;
  transition: all 0.15s ease;
}}
[data-testid="stTabs"] [role="tab"]:hover {{
  color: var(--dp-text) !important;
  background: rgba(255,255,255,0.03) !important;
}}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {{
  background: var(--dp-surface-alt) !important;
  color: var(--dp-text) !important;
  box-shadow: 0 1px 2px rgba(0,0,0,0.3);
}}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
  display: none;
}}
[data-testid="stTabs"] [data-baseweb="tab-border"] {{
  display: none;
}}

/* ---- Buttons: rounded, subtle hover ---- */
button[kind="secondary"], button[kind="primary"] {{
  border-radius: 8px !important;
  font-weight: 500 !important;
  transition: all 0.15s ease;
}}
button[kind="primary"] {{
  background: linear-gradient(135deg, var(--dp-mint) 0%, var(--dp-mint) 100%) !important;
  color: #0a1a14 !important;
  border: none !important;
  box-shadow: 0 2px 8px rgba(94, 237, 184, 0.25);
}}
button[kind="primary"]:hover {{
  box-shadow: 0 4px 12px rgba(94, 237, 184, 0.4);
  transform: translateY(-1px);
}}

/* ---- Sidebar: warmer surface tone ---- */
[data-testid="stSidebar"] {{
  background: var(--dp-surface);
  border-right: 1px solid var(--dp-border);
}}
[data-testid="stSidebar"] h2 {{
  font-size: 12px !important;
  font-weight: 700 !important;
  text-transform: uppercase !important;
  letter-spacing: 0.08em !important;
  color: var(--dp-mint) !important;
  margin-top: 18px !important;
}}

/* ---- Dataframes ---- */
[data-testid="stDataFrame"] {{
  border-radius: 10px;
  overflow: hidden;
  border: 1px solid var(--dp-border);
}}

/* ---- Info / warning banners ---- */
[data-testid="stAlert"] {{
  border-radius: 10px;
  border-left-width: 3px;
}}

/* ---- Page title — diamond mint→gold gradient on top-level titles ---- */
h1 {{
  background: linear-gradient(135deg, var(--dp-mint) 0%, var(--dp-gold) 100%);
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
  font-weight: 700 !important;
  letter-spacing: -0.02em !important;
}}

/* Scrollbars (webkit) */
::-webkit-scrollbar {{ width: 10px; height: 10px; }}
::-webkit-scrollbar-track {{ background: var(--dp-bg); }}
::-webkit-scrollbar-thumb {{ background: var(--dp-border-strong); border-radius: 5px; }}
::-webkit-scrollbar-thumb:hover {{ background: var(--dp-text-dim); }}
</style>
"""


def inject_theme() -> None:
    """Inject the global stylesheet. Safe to call multiple times — the
    last write wins, but every call writes the same content so it's a
    no-op visually. Pages that may be opened via direct URL on
    Streamlit Cloud's MPA-v1 routing should call this near the top.
    """
    st.markdown(_CSS, unsafe_allow_html=True)


def headline_chip(text: str, tier: str | None = None) -> str:
    """Return HTML for a pill-style chip used for the headline tier
    badge in the hero. Elite gets the gold→amber gradient (matching
    the logo arrow); other tiers get a translucent tier-colored fill.

    Use inside ``st.markdown(..., unsafe_allow_html=True)``.
    """
    tier_styles = {
        "Elite": (
            "background: linear-gradient(135deg, #FFD700 0%, #FFAA00 100%); "
            "color: #1a1208; box-shadow: 0 2px 8px rgba(255, 170, 0, 0.35);"
        ),
        "All-Star": (
            "background: rgba(255, 140, 66, 0.15); color: #FF8C42; "
            "border: 1px solid rgba(255, 140, 66, 0.35);"
        ),
        "Starter": (
            "background: rgba(94, 237, 184, 0.15); color: #5EEDB8; "
            "border: 1px solid rgba(94, 237, 184, 0.35);"
        ),
        "Platoon-Bench": (
            "background: rgba(154, 167, 190, 0.15); color: #9AA7BE; "
            "border: 1px solid rgba(154, 167, 190, 0.35);"
        ),
        "Bust": (
            "background: rgba(255, 107, 122, 0.15); color: #FF6B7A; "
            "border: 1px solid rgba(255, 107, 122, 0.35);"
        ),
    }
    style = tier_styles.get(tier or "", tier_styles["Starter"])
    return (
        f"<span style='display:inline-block;padding:4px 12px;"
        f"border-radius:999px;font-size:11px;font-weight:700;"
        f"letter-spacing:0.04em;vertical-align:middle;{style}'>"
        f"{text}</span>"
    )
