"""Smoke tests for ``cards.render_prospect_card``.

Covers the integration boundary between the data layer (app_data) and
the renderer (cards). The previous test_cards.py.pre_rewrite was
disabled by rename and tested an API that no longer exists; this
replaces it with a small set that pins the behavior we actually have.
Audit fix 2026-05-03.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "diamond.db"
pytestmark = pytest.mark.skipif(
    not DB_PATH.exists() or DB_PATH.stat().st_size == 0,
    reason="data/diamond.db not present (CI / fresh clone)",
)


def _top_prospect_payload():
    from diamond_projections.app_data import (
        build_card_payload, build_prospects_table,
    )
    df = build_prospects_table()
    top = df.nlargest(1, "p_mlber").iloc[0]
    return build_card_payload(int(top["player_id"]), top["player_type"])


class TestCardRender:
    def test_portrait_renders(self, tmp_path):
        """A standard portrait card should produce a PNG > 10 KB
        (sanity floor — anything smaller means matplotlib bailed
        early)."""
        from diamond_projections.cards import render_prospect_card

        payload = _top_prospect_payload()
        out = tmp_path / "card.png"
        render_prospect_card(
            player_data=payload["player_data"],
            projection=payload["projection"],
            comps=payload["comps"],
            odds_history=payload["history"],
            production=payload["production"],
            output_path=str(out),
            card_format="portrait",
        )
        assert out.exists()
        assert out.stat().st_size > 10_000
        # Verify it's a valid PNG
        img = Image.open(out)
        assert img.format == "PNG"
        assert img.size == (1080, 1260)

    @pytest.mark.parametrize("card_format,expected_size", [
        ("square", (1080, 1080)),
        ("landscape", (1200, 675)),
    ])
    def test_alternate_formats_render(self, tmp_path, card_format,
                                       expected_size):
        from diamond_projections.cards import render_prospect_card

        payload = _top_prospect_payload()
        out = tmp_path / f"card_{card_format}.png"
        render_prospect_card(
            player_data=payload["player_data"],
            projection=payload["projection"],
            comps=payload["comps"],
            odds_history=payload["history"],
            production=payload["production"],
            output_path=str(out),
            card_format=card_format,
        )
        assert out.exists()
        assert out.stat().st_size > 10_000
        img = Image.open(out)
        assert img.size == expected_size

    def test_empty_comps_renders(self, tmp_path):
        """When comps list is empty (rare — a player with no
        historical neighbors at any stage), the card should still
        render with the 'no comps available' fallback."""
        from diamond_projections.cards import render_prospect_card

        payload = _top_prospect_payload()
        out = tmp_path / "card_empty_comps.png"
        render_prospect_card(
            player_data=payload["player_data"],
            projection=payload["projection"],
            comps=[],  # explicit empty
            odds_history=payload["history"],
            production=payload["production"],
            output_path=str(out),
            card_format="portrait",
        )
        assert out.exists()
        assert out.stat().st_size > 10_000
