/**
 * Diamond Projections API types — v1.
 *
 * These mirror web/API_CONTRACT.md exactly. Phase 4 (FastAPI) implements the
 * contract; this file is the front end's source of truth. If the two ever
 * disagree, API_CONTRACT.md wins and this file is the bug.
 *
 * Conventions:
 *  - All keys are snake_case.
 *  - WAR is FanGraphs WAR (fWAR). Money is in millions of USD (`_m` suffix).
 *  - Ids are opaque strings. Never parse them.
 *  - Nullable means "the field is always present, value may be null".
 */

/* ------------------------------------------------------------------ */
/* Enums                                                               */
/* ------------------------------------------------------------------ */

/** Primary position as reported by the backend. Two-way players report `TWP`. */
export type Position =
  | "C"
  | "1B"
  | "2B"
  | "3B"
  | "SS"
  | "LF"
  | "CF"
  | "RF"
  | "DH"
  | "SP"
  | "RP"
  | "TWP";

export type PlayerType = "hitter" | "pitcher";

/**
 * prospect: rookie-eligible (< 130 MLB AB and < 50 MLB IP, the MLB rule).
 * mlb:      exhausted rookie eligibility, < 6.000 MLB service years.
 * vet:      >= 6.000 MLB service years.
 */
export type Status = "prospect" | "mlb" | "vet";

/**
 * minor_league: not on a 40-man roster (includes unsigned/amateur-signed).
 * pre_arb:      on the 40-man, < 3.000 service (Super Two counts as arb).
 * arb:          arbitration-eligible, on a one-year deal or unsigned.
 * guaranteed:   signed to a multi-year guaranteed MLB contract.
 * free_agent:   unsigned free agent as of `as_of_date`.
 */
export type ContractStatus = "minor_league" | "pre_arb" | "arb" | "guaranteed" | "free_agent";

/** Minor-league level for prospects; `MLB` once on the active roster. */
export type Level = "DSL" | "CPX" | "A" | "A+" | "AA" | "AAA" | "MLB";

/** Which projection model produced the trajectory (see "routing" in contract). */
export type ModelSource = "prospect" | "mlb" | "blend";

export type SortKey = "roc_war" | "war_3yr" | "surplus";
export type SortOrder = "desc" | "asc";

/* ------------------------------------------------------------------ */
/* Shared shapes                                                       */
/* ------------------------------------------------------------------ */

/** A projected quantity's distribution. Invariant: p10 <= p50 <= p90. */
export interface Band {
  p10: number;
  p50: number;
  p90: number;
  /**
   * Expected value (mean of the draws). The headline number and the ranking
   * metric: for a bust-or-star prospect the median sits near the bust outcome.
   */
  mean: number;
}

/** Ranks are 1-based over the full, unfiltered population at `as_of_date`. */
export interface Ranks {
  roc_war: number;
  war_3yr: number;
  surplus: number;
}

/** MLB service time. `display` is the conventional "Y.DDD" string (172 days/yr). */
export interface ServiceTime {
  years: number;
  days: number;
  /** years + days / 172, rounded to 3 decimals. The value used by service filters. */
  decimal: number;
  display: string;
}

/* ------------------------------------------------------------------ */
/* GET /rankings                                                        */
/* ------------------------------------------------------------------ */

export interface RankingsQuery {
  /** Comma-separated in the URL. OR within the list. */
  position?: Position[];
  player_type?: PlayerType;
  age_min?: number;
  age_max?: number;
  /** Org abbreviations (see /filters). `FA` selects unsigned free agents. */
  org?: string[];
  status?: Status[];
  service_min?: number;
  service_max?: number;
  contract?: ContractStatus[];
  /** Case- and accent-insensitive substring match on player name. */
  q?: string;
  sort?: SortKey;
  order?: SortOrder;
  limit?: number;
  offset?: number;
}

export interface RankingRow {
  id: string;
  name: string;
  position: Position;
  player_type: PlayerType;
  /** Decimal age at `as_of_date`, 1 decimal. */
  age: number;
  /** Parent MLB org abbreviation, or null for free agents. */
  org: string | null;
  level: Level;
  status: Status;
  contract_status: ContractStatus;
  service_time: ServiceTime;
  ranks: Ranks;
  /** Change in rank under the active `sort` vs the previous model run. Positive = moved up. null = new. */
  rank_delta: number | null;
  roc_war: Band;
  war_3yr: Band;
  /** $M. Can be negative. */
  surplus_m: Band;
  model_source: ModelSource;
  /** MLB CDN headshot, or null when the player has no MLBAM id. */
  headshot_url: string | null;
  /** MLB CDN team logo (SVG) for `org`, or null for free agents. */
  org_logo_url: string | null;
}

export interface RankingsResponse {
  items: RankingRow[];
  /** Total rows matching the filters (not the page size). */
  total: number;
  limit: number;
  offset: number;
  sort: SortKey;
  order: SortOrder;
}

/* ------------------------------------------------------------------ */
/* GET /players/{id}                                                    */
/* ------------------------------------------------------------------ */

export interface Contract {
  status: ContractStatus;
  /** Remaining guaranteed salary from the next season on, $M. 0 for pre-arb/minors. */
  guaranteed_remaining_m: number;
  /** Last season covered by a guaranteed deal, or null. */
  guaranteed_through: number | null;
  /** Average annual value of the current guaranteed deal, $M, or null. */
  aav_m: number | null;
  /** Season in which the player is first eligible for free agency, or null if already FA. */
  fa_eligible_season: number | null;
  /** Club/player/vesting options remaining, human-readable. Empty if none. */
  options: string[];
  /**
   * Deferred money, as FG describes it (e.g. "$68 million deferred annually,
   * to be paid 10 years after the contract year"), or null. Absent in older
   * snapshots.
   */
  deferrals?: string | null;
  /** FG's incentive terms, as listed; not valued in surplus. */
  incentives?: string | null;
  /**
   * Present value of the remaining guarantee, $M, for deals that defer
   * money (luxury-tax valuation). Surplus uses it as the cost. Otherwise null.
   */
  guaranteed_remaining_pv_m?: number | null;
}

export interface SurplusBreakdown {
  /** Projected WAR inside the surplus horizon. */
  horizon_war: Band;
  /** horizon_war × war_dollar_rate_m. */
  value_m: Band;
  /** Expected cost over the horizon: guaranteed salary + projected arb/pre-arb salary, $M. */
  cost_m: number;
  /** value_m − cost_m. Same as the row's surplus_m. */
  surplus_m: Band;
  /** Last season counted. */
  horizon_through: number;
  war_dollar_rate_m: number;
  /** Per-season breakdown (contract players). Absent in older snapshots. */
  by_season?: SeasonValue[];
}

export interface PlayerDetail extends RankingRow {
  bats: "L" | "R" | "S" | null;
  throws: "L" | "R" | null;
  /** ISO date. */
  birth_date: string;
  height_in: number | null;
  weight_lb: number | null;
  draft: { year: number; round: number; pick: number } | null;
  /** True if the player signed as an international amateur. */
  international: boolean;
  debut_season: number | null;
  /** Career-to-date MLB fWAR (0 for prospects). */
  career_war: number;
  contract: Contract;
  surplus: SurplusBreakdown;
  /** Weight on the MLB comp model in a blend (0 = pure prospect model, 1 = pure MLB). */
  mlb_model_weight: number;
  /**
   * Each model's own projection before weighting. Only when both models
   * projected the player (a prospect with MLB time); absent in older snapshots.
   */
  model_views?: { prospect: ModelView; mlb: ModelView } | null;
  /**
   * Two-way players only: each side's projection. The headline RoC, 3-yr
   * and surplus are their sum. Absent in older snapshots.
   */
  two_way_sides?: { hitting: ModelView; pitching: ModelView } | null;
  /**
   * Prospects only: calibrated chance of a 2+ fWAR career (the share of
   * simulated careers reaching 2 WAR). null for other players; absent in
   * older snapshots.
   */
  p_war2?: number | null;
  /**
   * Latest roster move since the season ended (MLB transactions feed), e.g.
   * a signing, trade, claim or release. null if none; absent in older snapshots.
   */
  latest_move?: { date: string; description: string } | null;
  /** First December Rule 5 draft he is eligible for (approximate). Absent in older snapshots. */
  rule5_eligible_season?: number | null;
  /** Outcome distributions (trade win probability). Absent in older snapshots. */
  dist?: Distribution;
  /** Free agents: estimated market AAV (null otherwise or below the sample's range). */
  market?: MarketEstimate | null;
  /** 40-man and options; null without roster data, absent in older snapshots. */
  options?: PlayerOptions | null;
  /** Latest unresolved designation / release / FA election. Absent in older snapshots. */
  availability?: Availability | null;
  last_org?: string | null;
  qo_eligible?: boolean | null;
  /** Qualifying offers received, oldest first. Absent in older snapshots. */
  qo_history?: QualifyingOffer[];
  /** This season's line vs what was expected, and the WAR per season it moved. null out of season. */
  season_to_date?: SeasonToDate | null;
}

/** One season at one level; rates are fractions, null when the source has no figure. */
interface StatLineBase {
  year: number;
  level: Level | "College";
  age: number | null;
  /** Clubs that season at that level, in order. */
  teams: string[];
  /** Minors only: wOBA / FIP translated to the MLB scale, as the prospect model reads it. */
  mlb_eq: number | null;
  /** MLB fWAR; null in the minors and for a season without FanGraphs data. */
  war: number | null;
}

export interface BattingLine extends StatLineBase {
  pa: number;
  avg: number | null;
  obp: number | null;
  slg: number | null;
  hr: number | null;
  sb: number | null;
  cs: number | null;
  bb_pct: number | null;
  k_pct: number | null;
  wrc_plus: number | null;
}

export interface PitchingLine extends StatLineBase {
  g: number;
  gs: number;
  sv: number | null;
  /** Box-score innings: 6.2 is six and two thirds. */
  ip: number;
  era: number | null;
  whip: number | null;
  k9: number | null;
  bb9: number | null;
  hr9: number | null;
  fip: number | null;
}

/** Newest season first, highest level first within a season. */
export interface PlayerStatsResponse {
  player_id: string;
  batting: BattingLine[];
  pitching: PitchingLine[];
}

export interface SeasonToDate {
  season: number;
  stat: "wOBA" | "FIP";
  /** PA for hitters, IP for pitchers. */
  volume: number;
  observed: number;
  expected: number;
  war_shift: number;
}

export interface QualifyingOffer {
  /** Season just ended when the offer was made (Nov 2026 → 2026). */
  offseason: number;
  club: string;
  decision: "accepted" | "rejected";
}

export interface ModelView {
  roc_war: Band;
  war_3yr: Band;
}

/* ------------------------------------------------------------------ */
/* GET /players/{id}/trajectory                                         */
/* ------------------------------------------------------------------ */

export interface PastSeason {
  season: number;
  age: number;
  /** MLB fWAR that season (summed across teams). */
  war: number;
  pa: number | null;
  ip: number | null;
}

export interface ProjectedSeason extends Band {
  season: number;
  age: number;
  /** Probability the player records any MLB playing time that season (0–1). */
  p_active: number;
}

export interface TrajectoryResponse {
  player_id: string;
  /** MLB seasons only, ascending. Empty for players without MLB time. */
  past: PastSeason[];
  /** Ascending, starting at as_of season + 1. Ends when p50 and p90 both round to 0 or at age 42. */
  projected: ProjectedSeason[];
}

/* ------------------------------------------------------------------ */
/* GET /players/{id}/comps                                              */
/* ------------------------------------------------------------------ */

export interface Comp {
  comp_id: string;
  name: string;
  debut_season: number;
  /** null while the comp is still active. */
  final_season: number | null;
  /** The comp's age and season at the matched point. */
  match_age: number;
  match_season: number;
  /** fWAR the comp produced AFTER the matched point (the outcome the model learns from). */
  outcome_war: number;
  /** True if the comp is still active, i.e. outcome_war is right-censored. */
  outcome_censored: boolean;
  /** 0–1; 1 = identical feature vector. */
  similarity: number;
  /** Normalised kNN weight; sums to 1 over the full k. */
  weight: number;
}

export interface CompsResponse {
  player_id: string;
  model_source: ModelSource;
  /** Neighbours used by the model (the list below is the top `limit`). */
  k: number;
  comps: Comp[];
}

/* ------------------------------------------------------------------ */
/* GET /filters                                                         */
/* ------------------------------------------------------------------ */

export interface Option<T extends string = string> {
  value: T;
  label: string;
  /** Rows in the full population with this value. */
  count: number;
}

export interface FiltersResponse {
  positions: (Option<Position> & { player_type: PlayerType })[];
  orgs: Option[];
  statuses: Option<Status>[];
  contract_statuses: Option<ContractStatus>[];
  age: { min: number; max: number };
  service: { min: number; max: number };
}

/* ------------------------------------------------------------------ */
/* GET /meta                                                            */
/* ------------------------------------------------------------------ */

export interface ValidationMetric {
  label: string;
  value: number | null;
  note: string | null;
}

export interface MetaResponse {
  api_version: "v1";
  model_version: string;
  /** ISO date the projections are as of. */
  as_of_date: string;
  /** ISO datetime the snapshot was built. */
  generated_at: string;
  war_dollar_rate_m: number;
  pool: {
    first_debut_season: number;
    last_debut_season: number;
    n_mlb_rows: number;
    n_prospect_rows: number;
  };
  population: { total: number; prospect: number; mlb: number; vet: number };
  /** Walk-forward validation summaries; values may be null until computed. */
  validation: ValidationMetric[];
  /** True only for the bundled fixture data. The real API always sends false. */
  is_fixture: boolean;
  /** Newest of `data_sources[].updated_at`: when an ingest last brought new data. */
  data_updated_at: string | null;
  data_sources: DataSource[];
  /** Set while the first projected season is being played; null before it starts. */
  season_progress: SeasonProgress | null;
}

export interface SeasonProgress {
  season: number;
  /** Share of the schedule still to play. RoC, 3-yr and surplus count only this share of the season. */
  remaining: number;
  /** org → [wins, losses]; empty when standings aren't ingested. */
  records: Record<string, [number, number]>;
}

export interface DataSource {
  source: string;
  /** ISO datetime of the source's newest row, or null if empty. */
  updated_at: string | null;
}

/* ------------------------------------------------------------------ */
/* Errors                                                               */
/* ------------------------------------------------------------------ */

export interface ApiError {
  error: { code: "not_found" | "invalid_param" | "internal"; message: string; param?: string };
}

/* ---------------- Teams ---------------- */

export interface TeamSummary {
  org: string;
  name: string;
  logo_url: string | null;
  /** Every ranked player in the org (MLB and minors). */
  players: number;
  /** Projected MLB roster: pre-arb, arb and guaranteed contracts. */
  roster_count: number;
  /** Sum of roster players' mean WAR in `next_season`. */
  roster_war_next: number;
  /** Sum of roster players' mean next-3-year WAR. */
  roster_war_3yr: number;
  /** Sum of every org player's mean surplus, $M. */
  surplus_m: number;
  /** Top 30 prospects (by RoC mean): summed RoC mean and surplus. */
  farm_roc_war: number;
  farm_surplus_m: number;
  top_prospect: { id: string; name: string; roc_war_mean: number } | null;
  /** Projected roster: Σ mean WAR in `next_season` by position. */
  war_next_by_pos: Partial<Record<Position, number>>;
  /** Expected salary and luxury-tax charge, next 5 seasons, $M. */
  payroll: PayrollSeason[];
  /** Ranked players on the club's 40-man roster; null without roster data. */
  forty_man_count: number | null;
}

export interface PayrollSeason {
  season: number;
  cost_m: number;
  cbt_m: number;
}

export interface TeamsResponse {
  /** First projected season (the roster's "next season"). */
  next_season: number | null;
  /** Luxury-tax thresholds, $M (2026 values carried forward). */
  cbt_thresholds_m: number[];
  items: TeamSummary[];
}

export interface RosterRow extends RankingRow {
  /** Mean projected WAR in `next_season`. */
  war_next: number;
}

export interface TeamResponse {
  next_season: number | null;
  /** Season the next tender and Rule 5 decisions are about: `next_season`, or the one after once it is underway. */
  decision_season: number | null;
  cbt_thresholds_m: number[];
  summary: TeamSummary;
  /** Sorted by `war_next` desc. */
  roster: RosterRow[];
  /** Top 30 prospects by RoC mean. */
  prospects: RankingRow[];
  /** Arb-eligible players whose expected salary next season is ≥80% of their expected value. */
  non_tender: NonTenderRow[];
  /** Off the 40-man roster and Rule 5 eligible this December, best first (up to 25). */
  rule5: Rule5Row[];
  /** Expected cost by season for every player with a paid season. */
  payroll_rows: PayrollRow[];
  /** 40-man roster: out of options first, then fewest left; 5+ years of service last. */
  forty_man: FortyManRow[];
}

export interface FortyManRow extends RosterRow {
  options: PlayerOptions;
}

/** 40-man membership and minor-league options (StatsAPI rosters and transactions). */
export interface PlayerOptions {
  on_40man: boolean;
  /** Seasons he used an option (20+ days on optional assignment), since 2010. */
  used: number[];
  /** Option years left of 3 (a 4th option year isn't modeled). */
  left: number;
  /** False with 5+ years of service: he must consent to an option. */
  optionable: boolean;
}

export interface NonTenderRow extends RankingRow {
  next: { war: number; value_m: number; cost_m: number; decision: string };
}

export interface Rule5Row extends RankingRow {
  rule5_eligible_season: number;
  /** First eligible this December. */
  newly_eligible: boolean;
}

export interface PayrollRow {
  id: string;
  name: string;
  position: Position;
  contract_status: ContractStatus;
  /** Keyed by season ("2027"). */
  seasons: Record<string, { cost_m: number; cbt_m: number; status: string; decision: string }>;
}

/** One season of the surplus calculation (`surplus.by_season`). */
export interface SeasonValue {
  season: number;
  status: string;
  /** controlled / guaranteed / exercised / declined / non-tendered / opted-out / stays */
  decision: string;
  war: number;
  value_m: number;
  cost_m: number;
  surplus_m: number;
  /** Luxury-tax charge (FG's CBT hit when known, else the cost). */
  cbt_m?: number;
  /** Only on a season being played, where `cost_m` is what is left: the full season's cost. */
  full_cost_m?: number;
}

/** 50 evenly spaced quantiles (1%..99%) of each metric's simulated outcomes. */
export interface Distribution {
  roc: number[];
  war3: number[];
  surplus_m: number[];
}

export interface FreeAgentRow extends RankingRow {
  /** Mean WAR, first 6 projected seasons. */
  war_by_season: number[];
  /** Club he left (from his release / free-agency election), or null. */
  last_org?: string | null;
  /** One club all last season and no QO before (QO requirements); null if unknown. */
  qo_eligible?: boolean | null;
  qo_history?: QualifyingOffer[];
  /** For 1..6 years: summed mean WAR and the AAV at the flat $/WAR. */
  fair_contracts: { years: number; war: number; aav_m: number }[];
  /** Estimated market AAV from recent free-agent deals; null below the sample's range. */
  market?: MarketEstimate | null;
}

export interface MarketEstimate {
  /** 5/4/3-weighted fWAR of the last three seasons (the model's input). */
  wwar: number;
  aav_m: number;
}

/** AAV = intercept_m + per_war_m × wWAR, fit on recent free-agent deals. */
export interface MarketModel {
  n_deals: number;
  /** First and last starting seasons of those deals. */
  first_seasons: [number, number];
  /** No estimate below this weighted WAR. */
  min_wwar: number;
  intercept_m: number;
  per_war_m: number;
}

export interface FreeAgentsResponse {
  first_season: number | null;
  war_dollar_rate_m: number;
  items: FreeAgentRow[];
  /** Null without enough deals to fit (or in older snapshots). */
  market_model?: MarketModel | null;
}

/* ---------------- History ---------------- */

export interface HistoryPoint {
  as_of_date: string;
  model_version: string;
  /** Means at that snapshot. */
  roc_war: number;
  war_3yr: number;
  surplus_m: number;
  ranks: Ranks;
  org: string | null;
  contract_status: ContractStatus;
}

export interface HistoryResponse {
  player_id: string;
  /** Oldest first; one point per snapshot where the projection moved. */
  points: HistoryPoint[];
}

/* ---------------- Market signals / waiver watch ---------------- */

export interface SignalRow extends RankingRow {
  last_war: number;
  /** Mean projected WAR next season. */
  next_war: number;
  /** next_war − last_war. */
  delta: number;
  last_pa: number | null;
  last_ip: number | null;
}

export interface SignalsResponse {
  last_season: number | null;
  next_season: number | null;
  /** Projection well above last season (bounce-back candidates), biggest gap first. */
  buy_low: SignalRow[];
  /** Projection well below last season (regression candidates). */
  sell_high: SignalRow[];
}

export interface Availability {
  kind: "designated" | "released" | "elected_fa";
  date: string;
  description: string;
  from_org: string | null;
}

export interface AvailableRow extends RankingRow {
  availability: Availability;
}

export interface AvailableResponse {
  since: string;
  items: AvailableRow[];
}

/** GET /decisions: one row per contract decision. */
export interface DecisionRow extends RankingRow {
  season: number;
  kind: "club_option" | "player_option" | "mutual_option" | "vesting_option" | "opt_out" | "arb";
  /** The surplus model's call on mean WAR: exercised / declined / moot (control already ended), stays / walks, controlled / non-tendered. */
  call: string;
  war: number | null;
  value_m: number | null;
  /** Option salary, the season's salary for opt-outs, or the expected arb salary. */
  salary_m: number | null;
  buyout_m: number | null;
  /** Distance from flipping the call, from the deciding side's view, $M. */
  margin_m: number | null;
}

/* ---------------- Draft picks ---------------- */

/**
 * One draft slot's value to the club that picks there: the realized surplus
 * of players taken around that slot (drafts in `DraftPicksResponse.drafts`),
 * minus the slot's recent signing bonus. `roc_war` is their realized career
 * fWAR, `war_3yr` the fWAR in the three seasons after the draft.
 */
export interface DraftPickValue {
  /** Overall pick number, 1-80. */
  pick: number;
  /** Drafted players pooled for the spread at this slot. */
  n: number;
  /** Mean signing bonus at this slot in recent drafts, $M (already in surplus_m). */
  bonus_m: number;
  /** Share of players at this slot who reached MLB. */
  p_mlb: number;
  surplus_m: Band;
  roc_war: Band;
  war_3yr: Band;
  dist: Distribution;
}

export interface DraftPicksResponse {
  /** First and last outcome drafts; null when the snapshot has no pick values. */
  drafts: [number, number] | null;
  bonus_drafts: [number, number] | null;
  data_through: number | null;
  /** Picks 1-80 in order; empty in snapshots before 2026-12-07. */
  items: DraftPickValue[];
}

export interface DecisionsResponse {
  next_season: number | null;
  war_dollar_rate_m: number;
  /** Sorted by season, then id, then kind. */
  items: DecisionRow[];
}
