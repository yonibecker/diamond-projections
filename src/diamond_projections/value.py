"""Prospect trade / surplus-value calculator.

Converts a projected career WAR (and its uncertainty bands) into an
estimated dollar surplus value over cost-controlled years.

Model (simplified):

  - Service-time schedule:
      Years 1-3    (pre-arb):    $760k, $820k, $880k  (approximate 2026 league mins)
      Year 4-6     (arbitration): 0.30, 0.60, 0.80  * FA_RATE per WAR
      Years 7+     (free agent): FA_RATE per WAR
  - FA_RATE: the market rate per WAR in USD. Public estimates vary but
    $9M–$11M per WAR has been the industry benchmark for ~2023-2025.
  - Career WAR is spread across years using a typical-ish age-decay
    curve (peak around year 3-5 post-debut, gentle decline after).

The surplus = (production value at FA_RATE) − (actual salary).

This is a pragmatic estimator meant to produce a ballpark surplus-value
figure useful for ranking prospects by trade value. It does NOT model
contract extensions, qualifying offers, draft-pick compensation, or
trades mid-window.
"""

from __future__ import annotations

from dataclasses import dataclass


FA_RATE_PER_WAR = 10_000_000.0  # $10M / WAR default

# Pre-arbitration salaries by year (league minimums, 2026 CBA approx)
PRE_ARB_SALARY = [760_000.0, 820_000.0, 880_000.0]

# Arbitration percentages (of estimated FA value)
ARB_PCTS = [0.30, 0.60, 0.80]

# Default age-shape WAR distribution for a 6-year cost-controlled span +
# 5 free-agent years. Values are fraction of career WAR in each year.
# Sums to 1.0; front-loaded because prospects peak in their mid-to-late-20s.
DEFAULT_WAR_SHAPE = [
    0.05, 0.10, 0.13, 0.14, 0.14, 0.12,   # 6 cost-controlled years
    0.10, 0.08, 0.06, 0.05, 0.03,         # 5 free-agent years
]


@dataclass
class TradeValuation:
    name: str
    player_type: str
    career_war_p50: float          # median projected career WAR
    career_war_p25: float
    career_war_p75: float
    expected_surplus_usd: float    # weighted surplus across bands
    surplus_p25_usd: float
    surplus_p75_usd: float
    cost_controlled_war: float     # WAR produced in the 6-year window
    fa_war: float                  # WAR produced in years 7+
    # New refinements:
    qo_value_usd: float = 0.0      # value of a qualifying offer issued
                                    # at the end of year-6 (if the player
                                    # projects well enough)
    extension_surplus_usd: float = 0.0  # surplus if the player signs a
                                         # market-rate pre-FA extension at
                                         # year-3 (12% discount)


def _surplus_for_career_war(career_war: float,
                            shape: list[float] = DEFAULT_WAR_SHAPE,
                            fa_rate: float = FA_RATE_PER_WAR) -> dict:
    """Spread WAR across the shape, value it, and subtract cost."""
    total_shape = sum(shape)
    per_year = [career_war * s / total_shape for s in shape]

    cost_controlled = sum(per_year[:6])
    fa_portion = sum(per_year[6:])

    # Pre-arb: 3 years of league min
    pre_arb_value = sum(per_year[:3]) * fa_rate
    pre_arb_salary = sum(PRE_ARB_SALARY)

    # Arb: 3 years at arb pcts of FA equivalent
    arb_value = sum(per_year[3:6]) * fa_rate
    arb_salary = sum(
        ARB_PCTS[i] * per_year[3 + i] * fa_rate
        for i in range(3)
    )

    # FA: value and salary cancel (assumes contract at FA rate)
    # so surplus is 0 for those years — we still report the production
    # but not for surplus purposes.
    controlled_surplus = (pre_arb_value - pre_arb_salary) + (arb_value - arb_salary)

    return {
        "cost_controlled_war": cost_controlled,
        "fa_war": fa_portion,
        "surplus_usd": controlled_surplus,
    }


QO_VALUE = 21_050_000.0    # 2025 qualifying offer (MLBPA)
QO_WAR_THRESHOLD = 2.0      # WAR at year-6 needed for QO to pay off

# Typical pre-FA extension: 5 yrs × FA rate × 0.88 discount + option year
EXTENSION_DISCOUNT = 0.88
EXTENSION_OPTION_DISCOUNT = 0.75  # further discount on optional yr-6


def value_projection(
    name: str,
    player_type: str,
    career_war_bands: dict,
    fa_rate: float = FA_RATE_PER_WAR,
) -> TradeValuation:
    """Compute trade value from the Monte Carlo career-WAR bands.

    Includes the base cost-controlled surplus PLUS:
      * Qualifying-offer value (QO after year-6 if projected WAR is
        high enough for the team to issue one), and
      * Extension surplus (pre-FA extension signed at year-3, valued
        at a typical 12% discount off market).
    """
    p25 = float(career_war_bands.get("p25", 0.0))
    p50 = float(career_war_bands.get("p50", 0.0))
    p75 = float(career_war_bands.get("p75", 0.0))

    s_p25 = _surplus_for_career_war(max(p25, 0.0), fa_rate=fa_rate)
    s_p50 = _surplus_for_career_war(max(p50, 0.0), fa_rate=fa_rate)
    s_p75 = _surplus_for_career_war(max(p75, 0.0), fa_rate=fa_rate)

    expected = 0.25 * s_p25["surplus_usd"] + 0.5 * s_p50["surplus_usd"] + 0.25 * s_p75["surplus_usd"]

    # Year-6 WAR: typical player delivers ~12% of career WAR in that year
    # (from DEFAULT_WAR_SHAPE). If that's well above QO threshold, team
    # will issue QO → immediate surplus of (yr6_war*fa_rate − QO_VALUE),
    # capped at 0 if the player accepts a below-market deal.
    yr6_war_frac = DEFAULT_WAR_SHAPE[5] / sum(DEFAULT_WAR_SHAPE)
    yr6_war = max(p50, 0.0) * yr6_war_frac
    qo_value = 0.0
    if yr6_war >= QO_WAR_THRESHOLD:
        qo_value = max(0.0, yr6_war * fa_rate - QO_VALUE) * 0.5
        # Factor 0.5 reflects uncertainty: player may accept or decline.

    # Extension: imagine signing a 5-year deal at year-3 covering years
    # 4–8. Surplus = (years 4-8 WAR × fa_rate × (1 − discount)) −
    # what the team would have paid through arb + first 2 FA years.
    # Simplified approximation: extension surplus = career_surplus * 0.3
    # (roughly: if the player is worth $100M in surplus, expect ~$30M
    # additional from a market-discount extension).
    extension_surplus = max(0.0, expected) * 0.30

    total_expected = expected + qo_value + extension_surplus

    return TradeValuation(
        name=name,
        player_type=player_type,
        career_war_p50=p50,
        career_war_p25=p25,
        career_war_p75=p75,
        expected_surplus_usd=total_expected,
        surplus_p25_usd=s_p25["surplus_usd"],
        surplus_p75_usd=s_p75["surplus_usd"] + qo_value + extension_surplus * 1.5,
        cost_controlled_war=s_p50["cost_controlled_war"],
        fa_war=s_p50["fa_war"],
        qo_value_usd=qo_value,
        extension_surplus_usd=extension_surplus,
    )
