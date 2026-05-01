"""Fetch and cache player headshots and team logos from MLB's CDN.

First-call downloads hit the network; subsequent calls read from
``data/images/``. If a download fails, we return None and the card
renderer falls back to a text-only bio.

URL patterns (as of 2026):
  Headshot (JPEG): https://img.mlbstatic.com/mlb-photos/image/upload/
                   w_213,q_auto:good,f_auto/v1/people/{mlb_id}/headshot/67/current
  Team logo (PNG): https://midfield.mlbstatic.com/v1/team/{team_id}/spots/256

The headshot endpoint returns a 1x transparent pixel if the player has
no photo on file — we treat files < 1KB as "no photo" and stash a
sentinel so we don't refetch them every run.
"""

from __future__ import annotations

import logging
from pathlib import Path

import httpx

from diamond_projections.config import DATA_DIR

logger = logging.getLogger(__name__)

IMAGE_DIR = DATA_DIR / "images"
HEADSHOT_DIR = IMAGE_DIR / "headshots"
LOGO_DIR = IMAGE_DIR / "logos"

HEADSHOT_URL = (
    "https://img.mlbstatic.com/mlb-photos/image/upload/"
    "w_213,q_auto:good,f_auto/v1/people/{mlb_id}/headshot/67/current"
)
LOGO_URL = "https://midfield.mlbstatic.com/v1/team/{team_id}/spots/256"

# Team name → MLB team ID (only the 30 parent clubs have logo IDs; MiLB
# affiliates map to their parent via MILB_TO_PARENT below).
MLB_TEAM_ID: dict[str, int] = {
    "Arizona Diamondbacks":   109,
    "Atlanta Braves":          144,
    "Baltimore Orioles":       110,
    "Boston Red Sox":          111,
    "Chicago Cubs":            112,
    "Chicago White Sox":       145,
    "Cincinnati Reds":         113,
    "Cleveland Guardians":     114,
    "Colorado Rockies":        115,
    "Detroit Tigers":          116,
    "Houston Astros":          117,
    "Kansas City Royals":      118,
    "Los Angeles Angels":      108,
    "Los Angeles Dodgers":     119,
    "Miami Marlins":           146,
    "Milwaukee Brewers":       158,
    "Minnesota Twins":         142,
    "New York Mets":           121,
    "New York Yankees":        147,
    "Athletics":               133,
    "Oakland Athletics":       133,
    "Philadelphia Phillies":   143,
    "Pittsburgh Pirates":      134,
    "San Diego Padres":        135,
    "San Francisco Giants":    137,
    "Seattle Mariners":        136,
    "St. Louis Cardinals":     138,
    "Tampa Bay Rays":          139,
    "Texas Rangers":           140,
    "Toronto Blue Jays":       141,
    "Washington Nationals":    120,
}


# MiLB affiliate → parent MLB team (as of 2025 affiliate assignments).
MILB_TO_PARENT: dict[str, str] = {
    # AAA — International League
    "Buffalo Bisons":                  "Toronto Blue Jays",
    "Charlotte Knights":               "Chicago White Sox",
    "Columbus Clippers":               "Cleveland Guardians",
    "Durham Bulls":                    "Tampa Bay Rays",
    "Gwinnett Stripers":               "Atlanta Braves",
    "Indianapolis Indians":            "Pittsburgh Pirates",
    "Iowa Cubs":                       "Chicago Cubs",
    "Jacksonville Jumbo Shrimp":       "Miami Marlins",
    "Lehigh Valley IronPigs":          "Philadelphia Phillies",
    "Louisville Bats":                 "Cincinnati Reds",
    "Memphis Redbirds":                "St. Louis Cardinals",
    "Nashville Sounds":                "Milwaukee Brewers",
    "Norfolk Tides":                   "Baltimore Orioles",
    "Omaha Storm Chasers":             "Kansas City Royals",
    "Rochester Red Wings":             "Washington Nationals",
    "Scranton/Wilkes-Barre RailRiders":"New York Yankees",
    "St. Paul Saints":                 "Minnesota Twins",
    "Syracuse Mets":                   "New York Mets",
    "Toledo Mud Hens":                 "Detroit Tigers",
    "Worcester Red Sox":               "Boston Red Sox",
    # AAA — Pacific Coast League
    "Albuquerque Isotopes":            "Colorado Rockies",
    "El Paso Chihuahuas":              "San Diego Padres",
    "Las Vegas Aviators":              "Athletics",
    "Oklahoma City Dodgers":           "Los Angeles Dodgers",
    "Reno Aces":                       "Arizona Diamondbacks",
    "Round Rock Express":              "Texas Rangers",
    "Sacramento River Cats":           "San Francisco Giants",
    "Salt Lake Bees":                  "Los Angeles Angels",
    "Sugar Land Space Cowboys":        "Houston Astros",
    "Tacoma Rainiers":                 "Seattle Mariners",
    # AA — Eastern League
    "Akron RubberDucks":               "Cleveland Guardians",
    "Altoona Curve":                   "Pittsburgh Pirates",
    "Binghamton Rumble Ponies":        "New York Mets",
    "Bowie Baysox":                    "Baltimore Orioles",
    "Chesapeake Baysox":               "Baltimore Orioles",
    "Erie SeaWolves":                  "Detroit Tigers",
    "Harrisburg Senators":             "Washington Nationals",
    "Hartford Yard Goats":             "Colorado Rockies",
    "New Hampshire Fisher Cats":       "Toronto Blue Jays",
    "Portland Sea Dogs":               "Boston Red Sox",
    "Reading Fightin Phils":           "Philadelphia Phillies",
    "Richmond Flying Squirrels":       "San Francisco Giants",
    "Somerset Patriots":               "New York Yankees",
    # AA — Southern League
    "Biloxi Shuckers":                 "Milwaukee Brewers",
    "Birmingham Barons":               "Chicago White Sox",
    "Chattanooga Lookouts":            "Cincinnati Reds",
    "Columbus Clingstones":            "Atlanta Braves",
    "Knoxville Smokies":               "Chicago Cubs",
    "Mississippi Braves":              "Atlanta Braves",
    "Montgomery Biscuits":             "Tampa Bay Rays",
    "Pensacola Blue Wahoos":           "Miami Marlins",
    "Rocket City Trash Pandas":        "Los Angeles Angels",
    "Tennessee Smokies":               "Chicago Cubs",
    # AA — Texas League
    "Amarillo Sod Poodles":            "Arizona Diamondbacks",
    "Arkansas Travelers":              "Seattle Mariners",
    "Corpus Christi Hooks":            "Houston Astros",
    "Frisco RoughRiders":              "Texas Rangers",
    "Midland RockHounds":              "Athletics",
    "Northwest Arkansas Naturals":     "Kansas City Royals",
    "San Antonio Missions":            "San Diego Padres",
    "Springfield Cardinals":           "St. Louis Cardinals",
    "Tulsa Drillers":                  "Los Angeles Dodgers",
    "Wichita Wind Surge":              "Minnesota Twins",

    # A+ (High-A) — South Atlantic, Midwest, Northwest
    "Aberdeen IronBirds":              "Baltimore Orioles",
    "Asheville Tourists":              "Houston Astros",
    "Beloit Sky Carp":                 "Miami Marlins",
    "Bowling Green Hot Rods":          "Tampa Bay Rays",
    "Brooklyn Cyclones":               "New York Mets",
    "Cedar Rapids Kernels":            "Minnesota Twins",
    "Dayton Dragons":                  "Cincinnati Reds",
    "Eugene Emeralds":                 "San Francisco Giants",
    "Everett AquaSox":                 "Seattle Mariners",
    "Fort Wayne TinCaps":              "San Diego Padres",
    "Great Lakes Loons":               "Los Angeles Dodgers",
    "Greensboro Grasshoppers":         "Pittsburgh Pirates",
    "Greenville Drive":                "Boston Red Sox",
    "Hickory Crawdads":                "Texas Rangers",
    "Hillsboro Hops":                  "Arizona Diamondbacks",
    "Hudson Valley Renegades":         "New York Yankees",
    "Jersey Shore BlueClaws":          "Philadelphia Phillies",
    "Lake County Captains":            "Cleveland Guardians",
    "Lansing Lugnuts":                 "Athletics",
    "Peoria Chiefs":                   "St. Louis Cardinals",
    "Quad Cities River Bandits":       "Kansas City Royals",
    "Rome Emperors":                   "Atlanta Braves",
    "South Bend Cubs":                 "Chicago Cubs",
    "Spokane Indians":                 "Colorado Rockies",
    "Vancouver Canadians":             "Toronto Blue Jays",
    "West Michigan Whitecaps":         "Detroit Tigers",
    "Wilmington Blue Rocks":           "Washington Nationals",
    "Winston-Salem Dash":              "Chicago White Sox",

    # A (Low-A) — Carolina, Florida State, California
    "Augusta GreenJackets":            "Atlanta Braves",
    "Bradenton Marauders":             "Pittsburgh Pirates",
    "Cape Cod Eagles":                 "Boston Red Sox",  # fallback
    "Carolina Mudcats":                "Milwaukee Brewers",
    "Charleston RiverDogs":            "Tampa Bay Rays",
    "Clearwater Threshers":            "Philadelphia Phillies",
    "Columbia Fireflies":              "Kansas City Royals",
    "Daytona Tortugas":                "Cincinnati Reds",
    "Delmarva Shorebirds":             "Baltimore Orioles",
    "Dunedin Blue Jays":               "Toronto Blue Jays",
    "Fayetteville Woodpeckers":        "Houston Astros",
    "Florida Fire Frogs":              "Atlanta Braves",
    "Fredericksburg Nationals":        "Washington Nationals",
    "Fresno Grizzlies":                "Colorado Rockies",
    "Inland Empire 66ers":             "Los Angeles Angels",
    "Jupiter Hammerheads":             "Miami Marlins",
    "Kannapolis Cannon Ballers":       "Chicago White Sox",
    "Lake Elsinore Storm":             "San Diego Padres",
    "Lakeland Flying Tigers":          "Detroit Tigers",
    "Lynchburg Hillcats":              "Cleveland Guardians",
    "Modesto Nuts":                    "Seattle Mariners",
    "Myrtle Beach Pelicans":           "Chicago Cubs",
    "Palm Beach Cardinals":            "St. Louis Cardinals",
    "Rancho Cucamonga Quakes":         "Los Angeles Dodgers",
    "Salem Red Sox":                   "Boston Red Sox",
    "San Jose Giants":                 "San Francisco Giants",
    "St. Lucie Mets":                  "New York Mets",
    "Stockton Ports":                  "Athletics",
    "Tampa Tarpons":                   "New York Yankees",
    "Visalia Rawhide":                 "Arizona Diamondbacks",

    # Rookie / Complex leagues — FCL and ACL
    "ACL Angels":                      "Los Angeles Angels",
    "ACL Athletics":                   "Athletics",
    "ACL Brewers":                     "Milwaukee Brewers",
    "ACL Cubs":                        "Chicago Cubs",
    "ACL Diamondbacks":                "Arizona Diamondbacks",
    "ACL Dodgers":                     "Los Angeles Dodgers",
    "ACL Giants":                      "San Francisco Giants",
    "ACL Guardians":                   "Cleveland Guardians",
    "ACL Mariners":                    "Seattle Mariners",
    "ACL Padres":                      "San Diego Padres",
    "ACL Rangers":                     "Texas Rangers",
    "ACL Reds":                        "Cincinnati Reds",
    "ACL Rockies":                     "Colorado Rockies",
    "ACL Royals":                      "Kansas City Royals",
    "ACL White Sox":                   "Chicago White Sox",
    "FCL Astros":                      "Houston Astros",
    "FCL Blue Jays":                   "Toronto Blue Jays",
    "FCL Braves":                      "Atlanta Braves",
    "FCL Cardinals":                   "St. Louis Cardinals",
    "FCL Marlins":                     "Miami Marlins",
    "FCL Mets":                        "New York Mets",
    "FCL Nationals":                   "Washington Nationals",
    "FCL Orioles":                     "Baltimore Orioles",
    "FCL Phillies":                    "Philadelphia Phillies",
    "FCL Pirates":                     "Pittsburgh Pirates",
    "FCL Rays":                        "Tampa Bay Rays",
    "FCL Red Sox":                     "Boston Red Sox",
    "FCL Tigers":                      "Detroit Tigers",
    "FCL Twins":                       "Minnesota Twins",
    "FCL Yankees":                     "New York Yankees",
}


def resolve_parent_team(team_name: str | None) -> str | None:
    """Return the parent MLB club for a team, if we can identify one."""
    if not team_name:
        return None
    if team_name in MLB_TEAM_ID:
        return team_name
    return MILB_TO_PARENT.get(team_name)


def _http_download(url: str, dest: Path, timeout: float = 10.0) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(url)
        if resp.status_code != 200:
            logger.debug("Image fetch %s -> %d", url, resp.status_code)
            return False
        if len(resp.content) < 500:
            # Tiny response: probably a 1x1 placeholder, not a real image
            return False
        dest.write_bytes(resp.content)
        return True
    except Exception as e:
        logger.debug("Image fetch failed (%s): %s", url, e)
        return False


def get_headshot(mlb_id: int | None) -> Path | None:
    """Return a local path to the player's headshot, or None."""
    if mlb_id is None:
        return None
    HEADSHOT_DIR.mkdir(parents=True, exist_ok=True)
    cache = HEADSHOT_DIR / f"{int(mlb_id)}.jpg"
    miss = HEADSHOT_DIR / f"{int(mlb_id)}.miss"
    if cache.exists():
        return cache
    if miss.exists():
        return None
    ok = _http_download(HEADSHOT_URL.format(mlb_id=int(mlb_id)), cache)
    if not ok:
        miss.touch()
        return None
    return cache


def get_team_logo(team_name: str | None) -> Path | None:
    """Return a local path to the team's logo, or None.

    Accepts either an MLB club name or a MiLB-affiliate name; MiLB
    affiliates are mapped to their parent MLB club's logo.
    """
    parent = resolve_parent_team(team_name)
    if parent is None:
        return None
    team_id = MLB_TEAM_ID.get(parent)
    if team_id is None:
        return None
    LOGO_DIR.mkdir(parents=True, exist_ok=True)
    cache = LOGO_DIR / f"{team_id}.png"
    miss = LOGO_DIR / f"{team_id}.miss"
    if cache.exists():
        return cache
    if miss.exists():
        return None
    ok = _http_download(LOGO_URL.format(team_id=team_id), cache)
    if not ok:
        miss.touch()
        return None
    return cache
