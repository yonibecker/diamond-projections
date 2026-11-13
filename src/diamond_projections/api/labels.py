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
}

_COMBINING = re.compile("[̀-ͯ]")


def fold(s: str) -> str:
    """Case- and accent-insensitive fold ("Peña" -> "pena"); same as the UI's ``fold``."""
    return _COMBINING.sub("", unicodedata.normalize("NFD", s)).lower()
