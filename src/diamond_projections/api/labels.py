"""Enums, display labels and name folding shared by the API and its writers.

Mirrors ``web/src/lib/query.ts`` (enum order) and ``web/src/lib/labels.ts``
(labels, org names). Phase 2 should build ``player_projections.name_search``
with :func:`fold` so ``q`` matching behaves exactly like the front end.
"""

from __future__ import annotations

import re
import unicodedata

POSITIONS = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "SP", "RP", "TWP"]
PITCHER_POSITIONS = {"SP", "RP"}
PLAYER_TYPES = ["hitter", "pitcher"]
STATUSES = ["prospect", "mlb", "vet"]
CONTRACTS = ["minor_league", "pre_arb", "arb", "guaranteed", "free_agent"]
SORTS = ["roc_war", "war_3yr", "surplus"]
ORDERS = ["desc", "asc"]

STATUS_LABEL = {"prospect": "Prospect", "mlb": "MLB", "vet": "Vet"}
CONTRACT_LABEL = {
    "minor_league": "Minor league",
    "pre_arb": "Pre-arb",
    "arb": "Arbitration",
    "guaranteed": "Guaranteed",
    "free_agent": "Free agent",
}

ORG_NAMES = {
    "ARI": "Arizona Diamondbacks",
    "ATH": "Athletics",
    "ATL": "Atlanta Braves",
    "BAL": "Baltimore Orioles",
    "BOS": "Boston Red Sox",
    "CHC": "Chicago Cubs",
    "CHW": "Chicago White Sox",
    "CIN": "Cincinnati Reds",
    "CLE": "Cleveland Guardians",
    "COL": "Colorado Rockies",
    "DET": "Detroit Tigers",
    "HOU": "Houston Astros",
    "KCR": "Kansas City Royals",
    "LAA": "Los Angeles Angels",
    "LAD": "Los Angeles Dodgers",
    "MIA": "Miami Marlins",
    "MIL": "Milwaukee Brewers",
    "MIN": "Minnesota Twins",
    "NYM": "New York Mets",
    "NYY": "New York Yankees",
    "PHI": "Philadelphia Phillies",
    "PIT": "Pittsburgh Pirates",
    "SDP": "San Diego Padres",
    "SEA": "Seattle Mariners",
    "SFG": "San Francisco Giants",
    "STL": "St. Louis Cardinals",
    "TBR": "Tampa Bay Rays",
    "TEX": "Texas Rangers",
    "TOR": "Toronto Blue Jays",
    "WSN": "Washington Nationals",
    # MLB-style abbreviations, which the snapshot writer emits.
    "CWS": "Chicago White Sox",
    "KC": "Kansas City Royals",
    "SD": "San Diego Padres",
    "SF": "San Francisco Giants",
    "TB": "Tampa Bay Rays",
    "WSH": "Washington Nationals",
}

# MLB Stats API team ids, for logo URLs.
MLB_TEAM_IDS = {
    "ARI": 109, "ATH": 133, "ATL": 144, "BAL": 110, "BOS": 111, "CHC": 112,
    "CHW": 145, "CIN": 113, "CLE": 114, "COL": 115, "DET": 116, "HOU": 117,
    "KCR": 118, "LAA": 108, "LAD": 119, "MIA": 146, "MIL": 158, "MIN": 142,
    "NYM": 121, "NYY": 147, "PHI": 143, "PIT": 134, "SDP": 135, "SEA": 136,
    "SFG": 137, "STL": 138, "TBR": 139, "TEX": 140, "TOR": 141, "WSN": 120,
    "CWS": 145, "KC": 118, "SD": 135, "SF": 137, "TB": 139, "WSH": 120,
}

# MLB's public image CDN. The headshot URL falls back to MLB's generic
# silhouette server-side when a player has no photo. MLB owns these images:
# fine for internal use, but a commercial public deploy should license them.
_HEADSHOT = ("https://img.mlbstatic.com/mlb-photos/image/upload/"
             "d_people:generic:headshot:67:current.png/w_120,q_auto:best/v1/people/{}/headshot/67/current")
_LOGO = "https://www.mlbstatic.com/team-logos/{}.svg"


def headshot_url(player_key: str | None) -> str | None:
    """Only ``m<mlbam_id>`` keys have an MLBAM id to look up."""
    if not player_key or not player_key.startswith("m") or not player_key[1:].isdigit():
        return None
    return _HEADSHOT.format(player_key[1:])


def org_logo_url(org: str | None) -> str | None:
    tid = MLB_TEAM_IDS.get(org or "")
    return _LOGO.format(tid) if tid else None


_COMBINING = re.compile("[̀-ͯ]")


def fold(s: str) -> str:
    """Case- and accent-insensitive fold ("Peña" -> "pena"); same as the UI's ``fold``."""
    return _COMBINING.sub("", unicodedata.normalize("NFD", s)).lower()
