"""Prospect trade calculator (legacy) + front-office surplus value.

The front-office surplus metric (``surplus_value``, $8M/WAR, contract-
aware) lives in the second half of this module; see its block comment.
The legacy calculator described below backs ``diamond value``.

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

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np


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


# ===========================================================================
# Front-office surplus value (Phase 3, 2026-11-12)
#
# Everything above this line is the legacy *prospect trade calculator*
# behind ``diamond value`` (career-WAR bands spread over a fixed shape,
# $10M/WAR). It is left untouched. The code below is the rebuild's
# surplus metric: it takes a per-season WAR projection (from whatever
# trajectory model produces one) plus the player's contract rows, and
# returns surplus $M. It is pure: no DB access, no model access.
#
# Definition (user decision, 2026-11-12):
#     surplus = Σ_{controlled future seasons} (WAR × $/WAR − salary)
#   with a flat $/WAR and no position or tier adjustments.
#
# "Controlled seasons" are the seasons the current club holds the
# player: guaranteed years, pre-arb and arb years, and option years
# that the decision rules below say get exercised. Free-agent seasons
# are excluded, because a free agent is assumed to sign at market rate
# (surplus ≈ 0 to whoever signs him).
#
# Option / control rules. Each decision uses the MEAN projected WAR for
# that season, and is then applied to every sample. That way the club
# and player decide on expectation instead of seeing each sample's
# outcome in advance.
#   club option / vesting option — exercised iff value > option salary;
#       otherwise the buyout is paid and control ends. (Vesting options
#       are treated as club options: we don't model the playing-time
#       triggers.)
#   player option — the player opts IN iff option salary > value (the
#       club eats the overpay); otherwise the buyout is paid and control
#       ends. A player option can only ever cost the club surplus.
#   mutual option — assumed declined (one side always wants out), so
#       the buyout is paid and control ends.
#   opt-out run — at the first season of a run of opt-out years the
#       player walks iff Σ remaining value > Σ remaining salary.
#   arb year — salary = the known figure (signed or FanGraphs
#       projection) when available, otherwise
#       ARB_SHARE_OF_VALUE[arb_year] × max(WAR, 0) × $/WAR, floored at
#       the league minimum. The club non-tenders (control ends) iff the
#       mean value < the mean salary.
#   pre-arb year — salary = the known figure or the league minimum.
#   guaranteed year — salary is owed whatever the WAR, so a projection
#       that ends early (retirement or release) leaves dead money and
#       negative surplus.
# ===========================================================================


# Flat market price of one win. Public estimates have ranged from about
# $8M to $10M+/WAR (2022-2026), and FanGraphs uses ~$8M. Kept as one
# constant so it's easy to revisit, e.g. to add inflation or a
# separate reliever price.
DOLLARS_PER_WAR = 8_000_000.0

# MLB minimum salary (2022-26 CBA). The CBA expires Dec 2026; seasons
# past the last known year reuse the last value until a new CBA sets it.
LEAGUE_MINIMUM_BY_SEASON = {
    2022: 700_000.0,
    2023: 720_000.0,
    2024: 740_000.0,
    2025: 760_000.0,
    2026: 780_000.0,
}

# Arb salary as a share of the season's market value (WAR × $/WAR).
# This is the classic 40/60/80 rule of thumb shaded down to 25/40/60,
# because arb awards trail value for good players. Arb year 4 only
# exists for Super Two players. Used only when no known salary figure
# exists for that season.
ARB_SHARE_OF_VALUE = {1: 0.25, 2: 0.40, 3: 0.60, 4: 0.70}

# Days in an MLB service year: "x.yyy" service time = x years + yyy days.
SERVICE_DAYS_PER_YEAR = 172

STATUS_GUARANTEED = "guaranteed"
STATUS_PRE_ARB = "pre_arb"
STATUS_ARB = "arb"
STATUS_CLUB_OPTION = "club_option"
STATUS_PLAYER_OPTION = "player_option"
STATUS_MUTUAL_OPTION = "mutual_option"
STATUS_VESTING_OPTION = "vesting_option"
STATUS_OPT_OUT = "opt_out"
STATUS_FREE_AGENT = "free_agent"

CONTRACT_STATUSES = frozenset({
    STATUS_GUARANTEED, STATUS_PRE_ARB, STATUS_ARB, STATUS_CLUB_OPTION,
    STATUS_PLAYER_OPTION, STATUS_MUTUAL_OPTION, STATUS_VESTING_OPTION,
    STATUS_OPT_OUT, STATUS_FREE_AGENT,
})


def league_minimum(season: int) -> float:
    """League-minimum salary for ``season``. Seasons past the last known
    CBA year reuse the latest value; earlier seasons reuse the earliest."""
    known = sorted(LEAGUE_MINIMUM_BY_SEASON)
    if season in LEAGUE_MINIMUM_BY_SEASON:
        return LEAGUE_MINIMUM_BY_SEASON[season]
    return LEAGUE_MINIMUM_BY_SEASON[known[-1] if season > known[-1] else known[0]]


def parse_service_time(raw) -> float | None:
    """Convert MLB service time "Y.DDD" (e.g. "2.103") into fractional
    years (2 + 103/172). Returns None for blank or unparseable input.
    Note that "1.100" means 1 year + 100 days, not 1.1 years."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        if "." in s:
            yrs, days = s.split(".", 1)
            days = (days + "000")[:3]
            return int(yrs) + min(int(days), SERVICE_DAYS_PER_YEAR) / SERVICE_DAYS_PER_YEAR
        return float(int(s))
    except ValueError:
        return None


@dataclass(frozen=True)
class ContractYear:
    """One season of a player's control. ``salary`` is the season's
    cash/option figure (None = unknown → modeled). ``buyout`` applies
    to option seasons only. ``arb_year`` (1-4) is used for modeled arb
    salaries; it defaults to 1 when unknown."""
    season: int
    status: str
    salary: float | None = None
    buyout: float = 0.0
    arb_year: int | None = None
    # Deals with deferred money: ``salary`` is the season's present-value
    # cost (FG's CBT hit) and ``nominal_salary`` the cash figure.
    nominal_salary: float | None = None

    def __post_init__(self):
        if self.status not in CONTRACT_STATUSES:
            raise ValueError(f"unknown contract status {self.status!r}")


# Super Two: the top 22% of the 2-3 year service class gets a 4th arb year.
# The cutoff has sat between 2.115 and 2.140 since 2012; 2.130 is typical.
SUPER_TWO_CUTOFF = 2 + 130 / SERVICE_DAYS_PER_YEAR


def is_super_two(service_years: float) -> bool:
    """Service (decimal years, measured after the season) in the Super Two
    band. The 86-days-in-the-prior-season requirement isn't checked."""
    return SUPER_TWO_CUTOFF <= float(service_years) < 3.0


def default_control_schedule(start_season: int,
                             service_years: float = 0.0,
                             super_two: bool | None = None) -> list[ContractYear]:
    """Modeled control years for a player with no contract on file.

    Assumes one full service year per season from ``start_season``:
    pre-arb while service < 3, arb while service < 6 (Super Two adds a
    4th arb year in place of the last pre-arb year), then free agency.
    ``super_two=None`` infers it from ``service_years`` (``is_super_two``).
    For a prospect who hasn't debuted, pass the projected debut season
    as ``start_season``. Otherwise his minor-league years would burn
    control he doesn't actually lose.
    """
    out: list[ContractYear] = []
    s = max(0.0, float(service_years))
    season = start_season
    arb_n = 0
    if super_two is None:
        super_two = is_super_two(s)
    pre_arb_cut = 2.0 if super_two else 3.0
    while s < 6.0:
        if s < pre_arb_cut:
            out.append(ContractYear(season, STATUS_PRE_ARB))
        else:
            arb_n += 1
            out.append(ContractYear(season, STATUS_ARB, arb_year=arb_n))
        s += 1.0
        season += 1
    out.append(ContractYear(season, STATUS_FREE_AGENT))
    return out


@dataclass
class SeasonSurplus:
    season: int
    status: str
    decision: str            # "controlled", "exercised", "declined", "non-tendered", ...
    war_mean: float
    value_mean_usd: float
    cost_mean_usd: float
    surplus_mean_usd: float


@dataclass
class SurplusResult:
    """Surplus in $M. ``point`` is the mean over samples (equal to the
    single value for a point projection); p10/p50/p90 are quantiles of
    the per-sample total surplus."""
    point: float
    p10: float
    p50: float
    p90: float
    controlled_seasons: int
    by_season: list[SeasonSurplus] = field(default_factory=list)
    # Per-sample total surplus in $M (length 1 for a point projection), so
    # callers can pool results across separately-valued groups of draws.
    samples_m: np.ndarray | None = None


def _normalize_war(war_by_season: Mapping[int, float | Sequence[float]]
                   ) -> tuple[list[int], np.ndarray]:
    """→ (sorted seasons, matrix [n_samples, n_seasons]). Scalars
    broadcast across samples; every sequence must have the same length
    (sample i across seasons = one joint trajectory draw)."""
    seasons = sorted(int(s) for s in war_by_season)
    lengths = {len(v) for v in war_by_season.values()
               if isinstance(v, (list, tuple, np.ndarray))}
    if len(lengths) > 1:
        raise ValueError(f"WAR sample arrays differ in length: {sorted(lengths)}")
    n = lengths.pop() if lengths else 1
    if n == 0:
        raise ValueError("empty WAR sample array")
    mat = np.zeros((n, len(seasons)))
    for j, s in enumerate(seasons):
        v = war_by_season[s]
        arr = np.asarray(v, dtype=float).reshape(-1)
        if np.isnan(arr).any():
            raise ValueError(f"NaN WAR for season {s}")
        mat[:, j] = arr if arr.size == n else arr[0]
    return seasons, mat


def surplus_value(war_by_season: Mapping[int, float | Sequence[float]],
                  contract: Sequence[ContractYear] | None = None,
                  *,
                  start_season: int | None = None,
                  service_years: float = 0.0,
                  dollars_per_war: float = DOLLARS_PER_WAR) -> SurplusResult:
    """Surplus value ($M) of a player to his current club.

    ``war_by_season`` maps future season → projected WAR, as a float
    (point) or an equal-length sequence of samples (joint trajectory
    draws). Seasons missing from the projection count as 0 WAR.

    ``contract`` is the player's control rows. When it's empty or None,
    a modeled schedule (``default_control_schedule``) starts at
    ``start_season`` with ``service_years`` of service. Only seasons
    >= ``start_season`` count (default: the first projected season).
    Option and control rules are documented in the block comment above.
    """
    w_seasons, w_mat = _normalize_war(war_by_season) if war_by_season else ([], np.zeros((1, 0)))
    n = w_mat.shape[0]
    war_col = {s: w_mat[:, j] for j, s in enumerate(w_seasons)}
    if start_season is None:
        if w_seasons:
            start_season = w_seasons[0]
        elif contract:
            start_season = min(c.season for c in contract)
        else:
            return SurplusResult(0.0, 0.0, 0.0, 0.0, 0)

    rows = sorted((c for c in (contract or []) if c.season >= start_season),
                  key=lambda c: c.season)
    if not contract:
        rows = default_control_schedule(start_season, service_years)

    total = np.zeros(n)
    by_season: list[SeasonSurplus] = []
    controlled = 0

    def _add(c: ContractYear, decision: str, cost: np.ndarray, counts_value: bool):
        nonlocal total, controlled
        war = war_col.get(c.season, np.zeros(n))
        value = war * dollars_per_war if counts_value else np.zeros(n)
        surplus = value - cost
        total = total + surplus
        if counts_value:
            controlled += 1
        by_season.append(SeasonSurplus(
            season=c.season, status=c.status, decision=decision,
            war_mean=float(war.mean()), value_mean_usd=float(value.mean()),
            cost_mean_usd=float(cost.mean()), surplus_mean_usd=float(surplus.mean()),
        ))

    i = 0
    while i < len(rows):
        c = rows[i]
        war = war_col.get(c.season, np.zeros(n))
        value_mean = float(war.mean()) * dollars_per_war
        salary = c.salary

        if c.status == STATUS_FREE_AGENT:
            break

        if c.status == STATUS_GUARANTEED:
            _add(c, "guaranteed", np.full(n, float(salary or 0.0)), True)

        elif c.status == STATUS_PRE_ARB:
            cost = salary if salary is not None else league_minimum(c.season)
            _add(c, "controlled", np.full(n, float(cost)), True)

        elif c.status == STATUS_ARB:
            floor = league_minimum(c.season)
            if salary is not None:
                cost = np.full(n, float(salary))
            else:
                share = ARB_SHARE_OF_VALUE.get(c.arb_year or 1, ARB_SHARE_OF_VALUE[3])
                cost = np.maximum(floor, share * np.maximum(war, 0.0) * dollars_per_war)
            if value_mean < float(cost.mean()):
                # Informational: what tendering would have cost. Control ends
                # here, so nothing is added to the totals.
                by_season.append(SeasonSurplus(c.season, c.status, "non-tendered",
                                               float(war.mean()), value_mean, float(cost.mean()),
                                               value_mean - float(cost.mean())))
                break
            _add(c, "controlled", cost, True)

        elif c.status in (STATUS_CLUB_OPTION, STATUS_VESTING_OPTION):
            if salary is not None and value_mean > salary:
                _add(c, "exercised", np.full(n, float(salary)), True)
            else:
                _add(c, "declined", np.full(n, float(c.buyout or 0.0)), False)
                break

        elif c.status == STATUS_PLAYER_OPTION:
            if salary is not None and salary > value_mean:
                _add(c, "exercised", np.full(n, float(salary)), True)
            else:
                _add(c, "declined", np.full(n, float(c.buyout or 0.0)), False)
                break

        elif c.status == STATUS_MUTUAL_OPTION:
            _add(c, "declined", np.full(n, float(c.buyout or 0.0)), False)
            break

        elif c.status == STATUS_OPT_OUT:
            j = i
            while j < len(rows) and rows[j].status == STATUS_OPT_OUT:
                j += 1
            run = rows[i:j]
            rem_value = sum(float(war_col.get(r.season, np.zeros(n)).mean())
                            for r in run) * dollars_per_war
            rem_salary = sum(float(r.salary or 0.0) for r in run)
            if rem_value > rem_salary:
                by_season.append(SeasonSurplus(c.season, c.status, "opted-out",
                                               float(war.mean()), 0.0, 0.0, 0.0))
                break
            for r in run:
                _add(r, "stays", np.full(n, float(r.salary or 0.0)), True)
            i = j
            continue

        i += 1

    to_m = 1e-6
    if n == 1:
        p10 = p50 = p90 = float(total[0])
    else:
        p10, p50, p90 = (float(x) for x in np.percentile(total, [10, 50, 90]))
    return SurplusResult(
        point=float(total.mean()) * to_m,
        p10=p10 * to_m, p50=p50 * to_m, p90=p90 * to_m,
        controlled_seasons=controlled,
        by_season=by_season,
        samples_m=total * to_m,
    )
