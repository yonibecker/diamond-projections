"""Park-factor library.

A park factor of 1.00 means the park plays neutral for run scoring.
1.10 means the park inflates runs by ~10%; 0.90 deflates by ~10%.

We keep this table static and seeded from publicly-known factors because
park effects are small enough (±5% at most for all but a few parks) and
stable enough year-over-year that maintaining a live-updating feed is
not worth the complexity for this project's scope.

When applying to MiLBe, we divide the player's raw wOBA by the park
factor before translation: `wOBA_neutral = wOBA_raw / park_factor`.

Sources:
- MLB park factors — Baseball Savant 3-year rolling (2022-2024, publicly
  published on savant.mlb.com/visuals/statcast-park-factors).
- MiLB park factors — FanGraphs MiLB park factors pages; only the most
  extreme parks seeded here. All others default to 1.00.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# MLB park factors (runs-scored, 3-year average, 2022-2024)
# ---------------------------------------------------------------------------
# Key is the team name as it typically appears in our Season.team field.
# 1.00 = neutral; >1.00 = hitter-friendly; <1.00 = pitcher-friendly.
MLB_PARK_FACTOR: dict[str, float] = {
    # Extreme hitter-friendly
    "Colorado Rockies":       1.18,
    "Cincinnati Reds":        1.07,
    "Boston Red Sox":         1.06,
    "Philadelphia Phillies":  1.04,
    "Arizona Diamondbacks":   1.04,
    "Toronto Blue Jays":      1.03,
    "Chicago Cubs":           1.02,
    "Kansas City Royals":     1.02,
    "Baltimore Orioles":      1.01,
    "Texas Rangers":          1.01,
    "Washington Nationals":   1.01,
    "Atlanta Braves":         1.00,
    "Houston Astros":         1.00,
    "Milwaukee Brewers":      1.00,
    "New York Yankees":       1.00,
    "Los Angeles Angels":     0.99,
    "Minnesota Twins":        0.99,
    "Pittsburgh Pirates":     0.99,
    "Tampa Bay Rays":         0.99,
    "Chicago White Sox":      0.98,
    "Cleveland Guardians":    0.98,
    "Detroit Tigers":         0.98,
    "Los Angeles Dodgers":    0.97,
    "Athletics":              0.97,
    "Oakland Athletics":      0.97,
    "Seattle Mariners":       0.96,
    "San Diego Padres":       0.95,
    "New York Mets":          0.95,
    "St. Louis Cardinals":    0.95,
    "San Francisco Giants":   0.93,
    "Miami Marlins":          0.92,
}

# ---------------------------------------------------------------------------
# Notable MiLB park factors (extreme parks only — all others default 1.00)
# ---------------------------------------------------------------------------
MILB_PARK_FACTOR: dict[str, float] = {
    # AAA — Pacific Coast League (altitude / dry air)
    "Las Vegas Aviators":         1.17,
    "Albuquerque Isotopes":       1.14,
    "El Paso Chihuahuas":         1.11,
    "Reno Aces":                  1.12,
    "Sugar Land Space Cowboys":   1.05,
    "Tacoma Rainiers":            1.02,
    "Round Rock Express":         1.03,
    "Oklahoma City Dodgers":      1.02,
    "Sacramento River Cats":      0.97,
    "Salt Lake Bees":             1.09,

    # AAA — International League (generally closer to MLB)
    "Buffalo Bisons":             0.96,
    "Charlotte Knights":          1.04,
    "Columbus Clippers":          0.98,
    "Durham Bulls":               0.98,
    "Indianapolis Indians":       0.97,
    "Iowa Cubs":                  1.03,
    "Jacksonville Jumbo Shrimp":  0.96,
    "Lehigh Valley IronPigs":     0.97,
    "Louisville Bats":            0.97,
    "Memphis Redbirds":           0.97,
    "Nashville Sounds":           0.99,
    "Norfolk Tides":              0.95,
    "Omaha Storm Chasers":        1.02,
    "Rochester Red Wings":        0.97,
    "Scranton/Wilkes-Barre RailRiders": 0.97,
    "St. Paul Saints":            1.01,
    "Syracuse Mets":              0.96,
    "Toledo Mud Hens":            0.98,
    "Worcester Red Sox":          0.97,

    # AA — notable hitter / pitcher parks
    "Midland RockHounds":         1.08,
    "Amarillo Sod Poodles":       1.10,
    "Frisco RoughRiders":         1.05,
    "Hartford Yard Goats":        0.96,
    "New Hampshire Fisher Cats":  0.96,
    "Portland Sea Dogs":          0.95,
    "Richmond Flying Squirrels":  0.94,

    # A+ — notable parks
    "Asheville Tourists":         1.09,
    "Rome Emperors":              1.05,
    "Spokane Indians":            1.06,

    # A — notable parks
    "Clearwater Threshers":       0.94,
    "Jupiter Hammerheads":        0.94,
    "Lakeland Flying Tigers":     0.94,
}


_unmapped_teams_seen: set[str] = set()


def park_factor(team: str | None) -> float:
    """Look up the park factor for a given team. Returns 1.00 if unknown.

    Audit note (2026-04-30): MLB_PARK_FACTOR and MILB_PARK_FACTOR have
    zero name overlap, so the level-distinct lookup is safe — there is
    no scenario where a MiLB team accidentally picks up an MLB factor.
    Coverage is partial (~42 MiLB teams seeded vs hundreds in the data);
    unmapped teams fall through to 1.0 (neutral), which is the correct
    no-op behavior. We track unmapped names so feature builds can log
    a coverage summary rather than silently neutralizing every row.
    """
    if not team:
        return 1.0
    if team in MLB_PARK_FACTOR:
        return MLB_PARK_FACTOR[team]
    if team in MILB_PARK_FACTOR:
        return MILB_PARK_FACTOR[team]
    _unmapped_teams_seen.add(team)
    return 1.0


def park_factor_coverage_summary() -> dict:
    """Return diagnostic state about which team names hit the 1.0 fallback
    since process start. Intended for one-line logging at the end of a
    feature build."""
    return {
        "n_unmapped_unique": len(_unmapped_teams_seen),
        "sample": sorted(_unmapped_teams_seen)[:5],
    }


def apply_park_factor(raw: float, team: str | None) -> float:
    """Park-neutralize a raw rate stat (wOBA / OPS / etc).

    Divides the raw value by the team's park factor so the result is the
    park-neutral equivalent. For a park factor of 1.10, a .350 wOBA
    becomes .318 park-neutral.
    """
    pf = park_factor(team)
    if pf <= 0:
        return raw
    return raw / pf
