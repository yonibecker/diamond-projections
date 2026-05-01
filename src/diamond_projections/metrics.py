"""Advanced metric calculators: wOBA, FIP, xFIP, BABIP, K-BB%, and related stats.

wOBA linear weights are based on the FanGraphs standard weights (2019-2024 era).
Per-year league constants (lg_woba, woba_scale, fip_constant) are available for
2005-2025 to enable year-specific calculations. Functions fall back to the overall
average when no year is specified.
"""

from __future__ import annotations

from dataclasses import dataclass

# FanGraphs-style linear weights (2019-2024 era average)
WOBA_WEIGHTS = {
    "bb": 0.696,
    "hbp": 0.726,
    "single": 0.883,
    "double": 1.244,
    "triple": 1.569,
    "hr": 2.015,
}

# Per-year league constants from FanGraphs (approximate)
# Keys: lg_woba, woba_scale, fip_constant
YEARLY_CONSTANTS: dict[int, dict[str, float]] = {
    2005: {"lg_woba": 0.332, "woba_scale": 1.15, "fip_constant": 3.12},
    2006: {"lg_woba": 0.332, "woba_scale": 1.15, "fip_constant": 3.15},
    2007: {"lg_woba": 0.332, "woba_scale": 1.15, "fip_constant": 3.24},
    2008: {"lg_woba": 0.326, "woba_scale": 1.15, "fip_constant": 3.13},
    2009: {"lg_woba": 0.329, "woba_scale": 1.15, "fip_constant": 3.10},
    2010: {"lg_woba": 0.321, "woba_scale": 1.15, "fip_constant": 3.08},
    2011: {"lg_woba": 0.316, "woba_scale": 1.15, "fip_constant": 3.02},
    2012: {"lg_woba": 0.315, "woba_scale": 1.15, "fip_constant": 3.10},
    2013: {"lg_woba": 0.314, "woba_scale": 1.15, "fip_constant": 3.05},
    2014: {"lg_woba": 0.310, "woba_scale": 1.15, "fip_constant": 3.13},
    2015: {"lg_woba": 0.313, "woba_scale": 1.15, "fip_constant": 3.15},
    2016: {"lg_woba": 0.318, "woba_scale": 1.15, "fip_constant": 3.15},
    2017: {"lg_woba": 0.321, "woba_scale": 1.15, "fip_constant": 3.16},
    2018: {"lg_woba": 0.315, "woba_scale": 1.15, "fip_constant": 3.16},
    2019: {"lg_woba": 0.320, "woba_scale": 1.15, "fip_constant": 3.21},
    2020: {"lg_woba": 0.320, "woba_scale": 1.15, "fip_constant": 3.19},
    2021: {"lg_woba": 0.313, "woba_scale": 1.15, "fip_constant": 3.17},
    2022: {"lg_woba": 0.310, "woba_scale": 1.15, "fip_constant": 3.17},
    2023: {"lg_woba": 0.318, "woba_scale": 1.15, "fip_constant": 3.19},
    2024: {"lg_woba": 0.312, "woba_scale": 1.15, "fip_constant": 3.15},
    2025: {"lg_woba": 0.314, "woba_scale": 1.15, "fip_constant": 3.16},
}

# Default constants (average across all years) used when no year is specified
_all_lg_woba = [v["lg_woba"] for v in YEARLY_CONSTANTS.values()]
_all_fip_const = [v["fip_constant"] for v in YEARLY_CONSTANTS.values()]

LG_WOBA = round(sum(_all_lg_woba) / len(_all_lg_woba), 3)
WOBA_SCALE = 1.15
FIP_CONSTANT = round(sum(_all_fip_const) / len(_all_fip_const), 2)


def get_year_constants(year: int | None = None) -> dict[str, float]:
    """Return league constants for a given year.

    If *year* is ``None`` or not found in ``YEARLY_CONSTANTS``, returns the
    overall average defaults.
    """
    if year is not None and year in YEARLY_CONSTANTS:
        return YEARLY_CONSTANTS[year]
    return {
        "lg_woba": LG_WOBA,
        "woba_scale": WOBA_SCALE,
        "fip_constant": FIP_CONSTANT,
    }


@dataclass
class BattingLine:
    pa: int
    ab: int
    hits: int
    doubles: int
    triples: int
    home_runs: int
    walks: int
    strikeouts: int
    hbp: int
    sb: int = 0
    cs: int = 0

    @property
    def singles(self) -> int:
        return self.hits - self.doubles - self.triples - self.home_runs


@dataclass
class PitchingLine:
    ip: float
    hits_allowed: int
    earned_runs: int
    walks: int
    strikeouts: int
    home_runs_allowed: int


def calc_woba(b: BattingLine, year: int | None = None) -> float | None:
    """Calculate weighted on-base average from a batting line.

    wOBA = (wBB*BB + wHBP*HBP + w1B*1B + w2B*2B + w3B*3B + wHR*HR) / PA
    We approximate the denominator as PA (no IBB/SF breakdown in our data).

    If *year* is provided the year-specific league constants are available for
    downstream use, but wOBA weights are era-level constants and do not change
    per year here.
    """
    if not b.pa or b.pa == 0:
        return None

    numerator = (
        WOBA_WEIGHTS["bb"] * b.walks
        + WOBA_WEIGHTS["hbp"] * b.hbp
        + WOBA_WEIGHTS["single"] * b.singles
        + WOBA_WEIGHTS["double"] * b.doubles
        + WOBA_WEIGHTS["triple"] * b.triples
        + WOBA_WEIGHTS["hr"] * b.home_runs
    )
    return numerator / b.pa


def calc_wrc_plus(
    woba: float,
    lg_woba_or_year: float | int | None = None,
    lg_woba: float | None = None,
    year: int | None = None,
) -> float | None:
    """Calculate wRC+ (park-neutral not applied here -- raw equivalency only).

    Supports multiple calling conventions for backward compatibility:

    - ``calc_wrc_plus(woba)`` -- uses default constants
    - ``calc_wrc_plus(woba, lg_woba)`` -- legacy positional float (old API)
    - ``calc_wrc_plus(woba, year=2019)`` -- year-specific constants
    - ``calc_wrc_plus(woba, year=2019, lg_woba=0.320)`` -- explicit override

    When *year* is provided, per-year ``lg_woba`` and ``woba_scale`` are used
    automatically.  An explicit *lg_woba* keyword overrides the year lookup.
    """
    # Backward compatibility: if the second positional arg is a float, treat
    # it as lg_woba (the old signature).  If it's an int, treat as year.
    if lg_woba_or_year is not None:
        if isinstance(lg_woba_or_year, float):
            if lg_woba is None:
                lg_woba = lg_woba_or_year
        elif isinstance(lg_woba_or_year, int):
            if year is None:
                year = lg_woba_or_year

    constants = get_year_constants(year)
    effective_lg_woba = lg_woba if lg_woba is not None else constants["lg_woba"]
    effective_scale = constants["woba_scale"]

    if effective_lg_woba == 0:
        return None
    return (
        (woba - effective_lg_woba) / effective_scale + effective_lg_woba
    ) / effective_lg_woba * 100


def calc_fip(
    p: PitchingLine,
    fip_constant: float | None = None,
    year: int | None = None,
) -> float | None:
    """Calculate Fielding Independent Pitching.

    FIP = ((13*HR) + (3*BB) - (2*K)) / IP + FIP_constant

    When *year* is provided the year-specific FIP constant is used.  An
    explicit *fip_constant* overrides the year lookup.
    """
    if not p.ip or p.ip == 0:
        return None

    if fip_constant is None:
        fip_constant = get_year_constants(year)["fip_constant"]

    return (
        (13 * p.home_runs_allowed + 3 * p.walks - 2 * p.strikeouts) / p.ip
        + fip_constant
    )


def calc_xfip(
    p: PitchingLine,
    league_hr_per_9: float = 1.2,
    year: int | None = None,
    fip_constant: float | None = None,
) -> float | None:
    """Calculate expected Fielding Independent Pitching (xFIP).

    xFIP replaces actual HR allowed with an expected HR rate based on the
    league-average HR/9.  Since fly-ball data is not available, we approximate:

        xFIP = ((13 * (IP/9 * league_hr_per_9) + 3*BB - 2*K) / IP) + FIP_constant

    Parameters
    ----------
    p : PitchingLine
        The pitcher's stat line.
    league_hr_per_9 : float
        League-average HR per 9 innings (default 1.2).
    year : int | None
        Optional year for year-specific FIP constant.
    fip_constant : float | None
        Explicit FIP constant override.
    """
    if not p.ip or p.ip == 0:
        return None

    if fip_constant is None:
        fip_constant = get_year_constants(year)["fip_constant"]

    expected_hr = p.ip / 9 * league_hr_per_9
    return (
        (13 * expected_hr + 3 * p.walks - 2 * p.strikeouts) / p.ip
        + fip_constant
    )


def calc_babip(b: BattingLine) -> float:
    """Calculate Batting Average on Balls In Play.

    BABIP = (H - HR) / (AB - K - HR)

    Returns 0.0 if the denominator is <= 0 (not enough balls in play).
    We omit SF from the denominator because our data schema does not include it.
    """
    denom = b.ab - b.strikeouts - b.home_runs
    if denom <= 0:
        return 0.0
    return (b.hits - b.home_runs) / denom


def calc_k_pct(strikeouts: int, pa_or_bf: int) -> float | None:
    """K% = strikeouts / plate appearances (or batters faced)."""
    if not pa_or_bf or pa_or_bf == 0:
        return None
    return strikeouts / pa_or_bf


def calc_bb_pct(walks: int, pa_or_bf: int) -> float | None:
    """BB% = walks / plate appearances (or batters faced)."""
    if not pa_or_bf or pa_or_bf == 0:
        return None
    return walks / pa_or_bf


def calc_k_minus_bb_pct(strikeouts: int, walks: int, pa_or_bf: int) -> float | None:
    """K-BB% = (K - BB) / PA. Key pitching translation metric."""
    if not pa_or_bf or pa_or_bf == 0:
        return None
    return (strikeouts - walks) / pa_or_bf
