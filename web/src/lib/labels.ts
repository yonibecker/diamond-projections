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
