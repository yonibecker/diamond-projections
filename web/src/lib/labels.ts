import type { ContractStatus, Status } from "./types";

export const STATUS_LABEL: Record<Status, string> = { prospect: "Prospect", mlb: "MLB", vet: "Vet" };

export const CONTRACT_LABEL: Record<ContractStatus, string> = {
  minor_league: "Minor league",
  pre_arb: "Pre-arb",
  arb: "Arbitration",
  guaranteed: "Guaranteed",
  free_agent: "Free agent",
};

export const SORT_LABEL = { roc_war: "RoC fWAR", war_3yr: "3-yr fWAR", surplus: "Surplus $" } as const;

export const ORG_NAMES: Record<string, string> = {
  ARI: "Arizona Diamondbacks",
  ATH: "Athletics",
  ATL: "Atlanta Braves",
  BAL: "Baltimore Orioles",
  BOS: "Boston Red Sox",
  CHC: "Chicago Cubs",
  CHW: "Chicago White Sox",
  CIN: "Cincinnati Reds",
  CLE: "Cleveland Guardians",
  COL: "Colorado Rockies",
  DET: "Detroit Tigers",
  HOU: "Houston Astros",
  KCR: "Kansas City Royals",
  LAA: "Los Angeles Angels",
  LAD: "Los Angeles Dodgers",
  MIA: "Miami Marlins",
  MIL: "Milwaukee Brewers",
  MIN: "Minnesota Twins",
  NYM: "New York Mets",
  NYY: "New York Yankees",
  PHI: "Philadelphia Phillies",
  PIT: "Pittsburgh Pirates",
  SDP: "San Diego Padres",
  SEA: "Seattle Mariners",
  SFG: "San Francisco Giants",
  STL: "St. Louis Cardinals",
  TBR: "Tampa Bay Rays",
  TEX: "Texas Rangers",
  TOR: "Toronto Blue Jays",
  WSN: "Washington Nationals",
  // MLB-style abbreviations, which the snapshot writer emits.
  CWS: "Chicago White Sox",
  KC: "Kansas City Royals",
  SD: "San Diego Padres",
  SF: "San Francisco Giants",
  TB: "Tampa Bay Rays",
  WSH: "Washington Nationals",
};

/** Service-time presets shown in the filter popover. */
export const SERVICE_PRESETS = [
  { label: "< 1 yr", min: undefined, max: 0.999 },
  { label: "1–3 (pre-arb)", min: 1, max: 2.999 },
  { label: "3–6 (arb)", min: 3, max: 5.999 },
  { label: "6+ (FA-eligible)", min: 6, max: undefined },
] as const;

/** Age presets shown in the filter popover. Bounds are inclusive on decimal age. */
export const AGE_PRESETS = [
  { label: "≤ 21", min: undefined, max: 21.9 },
  { label: "22–25", min: 22, max: 25.9 },
  { label: "26–30", min: 26, max: 30.9 },
  { label: "31+", min: 31, max: undefined },
] as const;

/** MLB Stats API team ids, for logo URLs. Mirrors MLB_TEAM_IDS in api/labels.py. */
export const MLB_TEAM_IDS: Record<string, number> = {
  ARI: 109, ATH: 133, ATL: 144, BAL: 110, BOS: 111, CHC: 112,
  CHW: 145, CIN: 113, CLE: 114, COL: 115, DET: 116, HOU: 117,
  KCR: 118, LAA: 108, LAD: 119, MIA: 146, MIL: 158, MIN: 142,
  NYM: 121, NYY: 147, PHI: 143, PIT: 134, SDP: 135, SEA: 136,
  SFG: 137, STL: 138, TBR: 139, TEX: 140, TOR: 141, WSN: 120,
  CWS: 145, KC: 118, SD: 135, SF: 137, TB: 139, WSH: 120,
};

/** MLB CDN headshot; only `m<mlbam_id>` ids have one. Falls back to MLB's generic silhouette. */
export function headshotUrl(id: string | null | undefined): string | null {
  const m = id ? /^m(\d+)$/.exec(id) : null;
  return m
    ? `https://img.mlbstatic.com/mlb-photos/image/upload/d_people:generic:headshot:67:current.png/w_120,q_auto:best/v1/people/${m[1]}/headshot/67/current`
    : null;
}

export function orgLogoUrl(org: string | null | undefined): string | null {
  const t = org ? MLB_TEAM_IDS[org] : undefined;
  return t ? `https://www.mlbstatic.com/team-logos/${t}.svg` : null;
}
