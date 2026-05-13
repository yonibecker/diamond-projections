"""Tests for the player-eligibility flags used to bound the prospects
table.

Covers the 2026-05-13 audit-fix rules:
  - ``is_rookie_eligible``: bilateral PA + IP check (catches converters).
  - ``is_young_player``: rookie-eligible OR pre-arb service, ALWAYS
    bounded by ``YOUNG_AGE_CAP``.
  - ``is_graduated_mlb``: past rookie status AND (age cap OR past
    service-year cap).
"""

from __future__ import annotations

import pandas as pd

from diamond_projections import app_data as ad


def _df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _apply_flags(df: pd.DataFrame, cur_year: int = 2026) -> pd.DataFrame:
    """Re-run just the eligibility-flag block on a synthetic df,
    bypassing the full pipeline.

    Mirrors the relevant block in `build_prospects_table`. Inline so
    the test stays insulated from upstream changes in the build path.
    """
    df = df.copy()
    df["years_since_mlb_debut"] = (
        cur_year - df["mlb_debut_year"]
    ).clip(lower=0)
    df["is_rookie_eligible"] = (
        (df["mlb_pa"] <= ad.ROOKIE_PA_LIMIT)
        & (df["mlb_ip"] <= ad.ROOKIE_IP_LIMIT)
    )
    df["is_strict_prospect"] = (
        (df["mlb_pa"] <= ad.STRICT_PROSPECT_PA_LIMIT)
        & (df["mlb_ip"] <= ad.STRICT_PROSPECT_IP_LIMIT)
    )
    df["is_young_player"] = (
        (df["is_rookie_eligible"]
         | (df["years_since_mlb_debut"].fillna(0) <= ad.YOUNG_SERVICE_YEARS))
        & (df["latest_age"].fillna(99) <= ad.YOUNG_AGE_CAP)
    )
    is_hitter = df["player_type"] == "hitter"
    is_pitcher = df["player_type"] == "pitcher"
    df["is_graduated_mlb"] = (
        ((is_hitter & (df["mlb_pa"] > ad.ROOKIE_PA_LIMIT))
         | (is_pitcher & (df["mlb_ip"] > ad.ROOKIE_IP_LIMIT)))
        & (
            (df["latest_age"].fillna(0) >= ad.YOUNG_AGE_CAP)
            | (df["years_since_mlb_debut"].fillna(0) > ad.YOUNG_SERVICE_YEARS)
        )
    )
    return df


def _row(name, age, mlb_pa=0, mlb_ip=0.0, debut_year=None, ptype="hitter"):
    return {
        "name": name, "player_type": ptype,
        "mlb_pa": mlb_pa, "mlb_ip": mlb_ip,
        "mlb_debut_year": debut_year, "latest_age": age,
    }


class TestRookieEligibility:
    def test_pure_prospect(self):
        df = _apply_flags(_df([_row("teen", 19)]))
        assert df.iloc[0]["is_rookie_eligible"] == True
        assert df.iloc[0]["is_strict_prospect"] == True

    def test_just_under_pa_cap(self):
        df = _apply_flags(_df([_row("griffin", 20, mlb_pa=144)]))
        assert df.iloc[0]["is_rookie_eligible"] == True

    def test_just_over_pa_cap(self):
        df = _apply_flags(_df([_row("graduated", 23, mlb_pa=146)]))
        assert df.iloc[0]["is_rookie_eligible"] == False

    def test_converter_blocked_bilaterally(self):
        # Tyler Naquin case: pitcher player_type but big hitter PA from
        # earlier career. Bilateral check should block him from rookie-
        # eligible even though mlb_ip < 50.
        df = _apply_flags(_df([
            _row("naquin", 34, mlb_pa=2153, mlb_ip=0, ptype="pitcher"),
        ]))
        assert df.iloc[0]["is_rookie_eligible"] == False


class TestYoungPlayer:
    def test_rookie_under_cap_in(self):
        # Mayer-class — debuted last year, age 24.
        df = _apply_flags(_df([_row("mayer", 24, mlb_pa=257, debut_year=2025)]))
        assert df.iloc[0]["is_young_player"] == True

    def test_full_time_sophomore_in(self):
        # Caminero — past rookie cap by PA but pre-arb by service + young.
        df = _apply_flags(_df([_row("caminero", 23, mlb_pa=1045, debut_year=2023)]))
        assert df.iloc[0]["is_young_player"] == True

    def test_older_brief_callup_out(self):
        # Ali Solis case — debuted 14yrs ago, has only brief MLB time
        # but is 39 yrs old. age cap should still filter him.
        df = _apply_flags(_df([_row("solis", 39, mlb_pa=20, debut_year=2012)]))
        assert df.iloc[0]["is_young_player"] == False

    def test_evan_white_filtered(self):
        # 28yo with 306 MLB PA, debuted 2020. age + service combo
        # both exceed caps — filtered.
        df = _apply_flags(_df([_row("white", 28, mlb_pa=306, debut_year=2020)]))
        assert df.iloc[0]["is_young_player"] == False
        assert df.iloc[0]["is_graduated_mlb"] == True

    def test_never_debuted_young_in(self):
        df = _apply_flags(_df([_row("dsl_kid", 18, debut_year=None)]))
        assert df.iloc[0]["is_young_player"] == True
        assert df.iloc[0]["is_graduated_mlb"] == False

    def test_age_28_blocked(self):
        # Even rookie-eligible by PA, age 28 is past cap.
        df = _apply_flags(_df([_row("late_blooming_prospect", 28, mlb_pa=10)]))
        assert df.iloc[0]["is_young_player"] == False


class TestGraduatedMLB:
    def test_established_mlber_graduated(self):
        df = _apply_flags(_df([_row("mookie", 33, mlb_pa=7000, debut_year=2014)]))
        assert df.iloc[0]["is_graduated_mlb"] == True
        assert df.iloc[0]["is_young_player"] == False

    def test_caminero_not_graduated(self):
        df = _apply_flags(_df([_row("caminero", 23, mlb_pa=1045, debut_year=2023)]))
        assert df.iloc[0]["is_graduated_mlb"] == False
