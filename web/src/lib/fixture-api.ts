/**
 * In-process implementation of API_CONTRACT.md over the bundled fixtures.
 * This is the reference for filter/sort/pagination semantics; Phase 4's
 * FastAPI should produce byte-for-byte the same shapes.
 *
 * Pure functions over a dataset so they're unit-testable without the JSON.
 */
import type {
  CompsResponse,
  DecisionRow,
  DecisionsResponse,
  DraftPicksResponse,
  FortyManRow,
  MarketModel,
  AvailableResponse,
  FiltersResponse,
  FreeAgentsResponse,
  HistoryResponse,
  MetaResponse,
  PlayerDetail,
  PlayerStatsResponse,
  RankingRow,
  RankingsQuery,
  RankingsResponse,
  SortKey,
  NonTenderRow,
  PayrollRow,
  PayrollSeason,
  Rule5Row,
  SeasonValue,
  SignalRow,
  SignalsResponse,
  TeamResponse,
  TeamSummary,
  TeamsResponse,
  TrajectoryResponse,
} from "./types";
import { CONTRACTS, POSITIONS, STATUSES } from "./query";
import { CONTRACT_LABEL, ORG_NAMES, STATUS_LABEL, headshotUrl, orgLogoUrl } from "./labels";
import { fold } from "./format";

export interface FixtureData {
  players: PlayerDetail[];
  trajectories: Record<string, TrajectoryResponse>;
  comps: Record<string, CompsResponse>;
  meta: MetaResponse;
  draftPicks: DraftPicksResponse;
  market: MarketModel | null;
  /** Career lines by player id. */
  stats?: Record<string, Omit<PlayerStatsResponse, "player_id">>;
}

export class NotFoundError extends Error {
  status = 404;
}
export class InvalidParamError extends Error {
  status = 422;
  constructor(public param: string, message: string) {
    super(message);
  }
}

const metricOf = (row: RankingRow, key: SortKey) =>
  key === "surplus" ? row.surplus_m.mean : key === "war_3yr" ? row.war_3yr.mean : row.roc_war.mean;

/** Image URLs are derived from id + org (the API does the same), not stored. */
const images = (p: { id: string; org: string | null }) => ({
  headshot_url: headshotUrl(p.id),
  org_logo_url: orgLogoUrl(p.org),
});

function toRow(p: PlayerDetail): RankingRow {
  return {
    id: p.id,
    name: p.name,
    position: p.position,
    player_type: p.player_type,
    age: p.age,
    org: p.org,
    level: p.level,
    status: p.status,
    contract_status: p.contract_status,
    service_time: p.service_time,
    ranks: p.ranks,
    rank_delta: p.rank_delta,
    roc_war: p.roc_war,
    war_3yr: p.war_3yr,
    surplus_m: p.surplus_m,
    model_source: p.model_source,
    ...images(p),
  };
}

export function matches(row: RankingRow, q: RankingsQuery): boolean {
  if (q.position?.length) {
    const ok =
      q.position.includes(row.position) ||
      (row.position === "TWP" && q.position.some((p) => p === "DH" || p === "SP"));
    if (!ok) return false;
  }
  if (q.player_type && row.position !== "TWP" && row.player_type !== q.player_type) return false;
  if (q.age_min !== undefined && row.age < q.age_min) return false;
  if (q.age_max !== undefined && row.age > q.age_max) return false;
  if (q.org?.length && !q.org.includes(row.org ?? "FA")) return false;
  if (q.status?.length && !q.status.includes(row.status)) return false;
  if (q.contract?.length && !q.contract.includes(row.contract_status)) return false;
  const svc = row.service_time.decimal;
  if (q.service_min !== undefined && svc < q.service_min) return false;
  if (q.service_max !== undefined && svc > q.service_max) return false;
  if (q.q && !fold(row.name).includes(fold(q.q.trim()))) return false;
  return true;
}

export function validate(q: RankingsQuery) {
  const limit = q.limit ?? 200;
  if (!Number.isInteger(limit) || limit < 1 || limit > 1000)
    throw new InvalidParamError("limit", "limit must be an integer in 1..1000");
  const offset = q.offset ?? 0;
  if (!Number.isInteger(offset) || offset < 0) throw new InvalidParamError("offset", "offset must be >= 0");
  if (q.age_min !== undefined && q.age_max !== undefined && q.age_min > q.age_max)
    throw new InvalidParamError("age_min", "age_min must be <= age_max");
  if (q.service_min !== undefined && q.service_max !== undefined && q.service_min > q.service_max)
    throw new InvalidParamError("service_min", "service_min must be <= service_max");
  return { limit, offset };
}

export function rankings(data: FixtureData, q: RankingsQuery): RankingsResponse {
  const { limit, offset } = validate(q);
  const sort = q.sort ?? "roc_war";
  const order = q.order ?? "desc";
  const dir = order === "desc" ? -1 : 1;
  const rows = data.players.map(toRow).filter((r) => matches(r, q));
  rows.sort(
    (a, b) =>
      dir * (metricOf(a, sort) - metricOf(b, sort)) ||
      dir * (a.roc_war.mean - b.roc_war.mean) ||
      a.id.localeCompare(b.id),
  );
  return { items: rows.slice(offset, offset + limit), total: rows.length, limit, offset, sort, order };
}

export function player(data: FixtureData, id: string): PlayerDetail {
  const p = data.players.find((x) => x.id === id);
  if (!p) throw new NotFoundError(`player ${id} not found`);
  return { ...p, ...images(p) };
}

export function trajectory(data: FixtureData, id: string): TrajectoryResponse {
  const t = data.trajectories[id];
  if (!t) throw new NotFoundError(`player ${id} not found`);
  return t;
}

export function comps(data: FixtureData, id: string, limit = 10): CompsResponse {
  const c = data.comps[id];
  if (!c) throw new NotFoundError(`player ${id} not found`);
  if (!Number.isInteger(limit) || limit < 1 || limit > 30)
    throw new InvalidParamError("limit", "limit must be an integer in 1..30");
  return { ...c, comps: c.comps.slice(0, limit) };
}

export function filters(data: FixtureData): FiltersResponse {
  const ps = data.players;
  const count = <K extends keyof PlayerDetail>(k: K, v: PlayerDetail[K]) => ps.filter((p) => p[k] === v).length;
  const orgCounts = new Map<string, number>();
  for (const p of ps) orgCounts.set(p.org ?? "FA", (orgCounts.get(p.org ?? "FA") ?? 0) + 1);
  const orgs = [...orgCounts.entries()]
    .filter(([v]) => v !== "FA")
    .map(([value, n]) => ({ value, label: ORG_NAMES[value] ?? value, count: n }))
    .sort((a, b) => a.label.localeCompare(b.label));
  if (orgCounts.has("FA")) orgs.push({ value: "FA", label: "Free agent", count: orgCounts.get("FA")! });
  const ages = ps.map((p) => p.age);
  const svc = ps.map((p) => p.service_time.decimal);
  return {
    positions: POSITIONS.map((value) => ({
      value,
      label: value,
      count: count("position", value),
      player_type: value === "SP" || value === "RP" ? ("pitcher" as const) : ("hitter" as const),
    })).filter((o) => o.count > 0),
    orgs,
    statuses: STATUSES.map((value) => ({ value, label: STATUS_LABEL[value], count: count("status", value) })),
    contract_statuses: CONTRACTS.map((value) => ({
      value,
      label: CONTRACT_LABEL[value],
      count: count("contract_status", value),
    })),
    age: { min: Math.min(...ages), max: Math.max(...ages) },
    service: { min: Math.min(...svc), max: Math.max(...svc) },
  };
}

/* ---------------- Teams + history (mirrors api/store.py) ---------------- */

/** Contract statuses on a club's projected MLB roster. */
export const ROSTER_CONTRACTS = ["pre_arb", "arb", "guaranteed"];
export const FARM_SIZE = 30;
export const PAYROLL_YEARS = 5;
const PAID_DECISIONS = ["guaranteed", "controlled", "exercised", "stays", "declined"];
export const CBT_THRESHOLDS_M = [244, 264, 284, 304];
const NON_TENDER_COST_SHARE = 0.8;
const RULE5_LIST = 25;
const FA_CONTRACT_YEARS = 6;
const WAR_RATE_M = 8;

const seasonsOf = (p: PlayerDetail): SeasonValue[] => p.surplus?.by_season ?? [];

function payroll(players: PlayerDetail[], first: number | null): PayrollSeason[] {
  if (first === null) return [];
  const out: PayrollSeason[] = [];
  for (let season = first; season < first + PAYROLL_YEARS; season++) {
    let cost = 0;
    let cbt = 0;
    for (const p of players)
      for (const b of seasonsOf(p))
        if (b.season === season && PAID_DECISIONS.includes(b.decision)) {
          cost += b.full_cost_m ?? b.cost_m;
          cbt += b.cbt_m ?? b.cost_m;
        }
    out.push({ season, cost_m: roundTo(cost), cbt_m: roundTo(cbt) });
  }
  return out;
}

function byPosition(roster: PlayerDetail[], w: (id: string) => number): Record<string, number> {
  const acc: Record<string, number> = {};
  for (const p of roster) acc[p.position] = (acc[p.position] ?? 0) + w(p.id);
  const out: Record<string, number> = {};
  for (const k of Object.keys(acc).sort()) out[k] = roundTo(acc[k]);
  return out;
}

/** Half-up rounding (the Python API uses the same rule). */
const roundTo = (x: number, nd = 1) => Math.floor(x * 10 ** nd + 0.5) / 10 ** nd;
const byId = (a: { id: string }, b: { id: string }) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);

function nextSeason(data: FixtureData): number | null {
  let first: number | null = null;
  for (const t of Object.values(data.trajectories))
    for (const p of t.projected) if (first === null || p.season < first) first = p.season;
  return first;
}

function warNext(data: FixtureData, id: string, season: number | null): number {
  const p = data.trajectories[id]?.projected.find((x) => x.season === season);
  return p?.mean ?? 0;
}

function farm(players: PlayerDetail[]): PlayerDetail[] {
  return players
    .filter((p) => p.status === "prospect")
    .sort((a, b) => b.roc_war.mean - a.roc_war.mean || byId(a, b))
    .slice(0, FARM_SIZE);
}

function summary(data: FixtureData, org: string, orgPlayers: PlayerDetail[], season: number | null): TeamSummary {
  const players = [...orgPlayers].sort(byId);
  const roster = players.filter((p) => ROSTER_CONTRACTS.includes(p.contract_status));
  const f = farm(players);
  const sum = (xs: PlayerDetail[], fn: (p: PlayerDetail) => number) => xs.reduce((a, p) => a + fn(p), 0);
  return {
    org,
    name: ORG_NAMES[org] ?? org,
    logo_url: orgLogoUrl(org),
    players: players.length,
    roster_count: roster.length,
    roster_war_next: roundTo(sum(roster, (p) => warNext(data, p.id, season))),
    roster_war_3yr: roundTo(sum(roster, (p) => p.war_3yr.mean)),
    surplus_m: roundTo(sum(players, (p) => p.surplus_m.mean)),
    farm_roc_war: roundTo(sum(f, (p) => p.roc_war.mean)),
    farm_surplus_m: roundTo(sum(f, (p) => p.surplus_m.mean)),
    top_prospect: f.length ? { id: f[0].id, name: f[0].name, roc_war_mean: f[0].roc_war.mean } : null,
    war_next_by_pos: byPosition(roster, (id) => warNext(data, id, season)),
    payroll: payroll(players, season),
    forty_man_count: players.some((p) => p.options != null) ? players.filter(on40Man).length : null,
  };
}

export function teams(data: FixtureData): TeamsResponse {
  const season = nextSeason(data);
  const byOrg = new Map<string, PlayerDetail[]>();
  for (const p of data.players) if (p.org) byOrg.set(p.org, [...(byOrg.get(p.org) ?? []), p]);
  const items = [...byOrg.entries()].map(([org, ps]) => summary(data, org, ps, season));
  items.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  return { next_season: season, cbt_thresholds_m: CBT_THRESHOLDS_M, items };
}

/** Tender, option and Rule 5 decisions for a season being played were made last winter. */
function decisionSeason(data: FixtureData, first: number | null): number | null {
  return first !== null && data.meta.season_progress ? first + 1 : first;
}

export function team(data: FixtureData, org: string): TeamResponse {
  const code = org.toUpperCase();
  const players = data.players.filter((p) => p.org === code);
  if (!players.length) throw new NotFoundError(`team ${org} not found`);
  const season = nextSeason(data);
  const roster = players
    .filter((p) => ROSTER_CONTRACTS.includes(p.contract_status))
    .map((p) => ({ p, w: warNext(data, p.id, season) }))
    .sort((a, b) => b.w - a.w || b.p.roc_war.mean - a.p.roc_war.mean || byId(a.p, b.p));
  return {
    next_season: season,
    decision_season: decisionSeason(data, season),
    cbt_thresholds_m: CBT_THRESHOLDS_M,
    summary: summary(data, code, players, season),
    roster: roster.map(({ p, w }) => ({ ...toRow(p), war_next: roundTo(w, 2) })),
    prospects: farm(players).map(toRow),
    non_tender: nonTender(roster.map(({ p }) => p), decisionSeason(data, season)),
    rule5: rule5(players, decisionSeason(data, season)),
    payroll_rows: payrollRows(players, season),
    forty_man: fortyMan(data, players, season),
  };
}

/** 40-man with options: out of options first, then fewest left; 5+ years of service last. */
function fortyMan(data: FixtureData, players: PlayerDetail[], season: number | null): FortyManRow[] {
  const key = (p: PlayerDetail) => (p.options!.optionable ? p.options!.left : 9);
  return players
    .filter((p) => p.options?.on_40man)
    .map((p) => ({ p, w: warNext(data, p.id, season) }))
    .sort((a, b) => key(a.p) - key(b.p) || b.w - a.w || byId(a.p, b.p))
    .map(({ p, w }) => ({ ...toRow(p), war_next: roundTo(w, 2), options: p.options! }));
}

function nonTender(roster: PlayerDetail[], season: number | null): NonTenderRow[] {
  const out: NonTenderRow[] = [];
  for (const p of roster) {
    const b = seasonsOf(p).find((x) => x.season === season);
    if (!b || b.status !== "arb") continue;
    const thin = b.value_m <= 0 || b.cost_m >= NON_TENDER_COST_SHARE * b.value_m;
    if (b.decision === "non-tendered" || thin)
      out.push({ ...toRow(p), next: { war: b.war, value_m: b.value_m, cost_m: b.cost_m, decision: b.decision } });
  }
  return out.sort((a, b) => a.next.value_m - a.next.cost_m - (b.next.value_m - b.next.cost_m) || byId(a, b));
}

function rule5(players: PlayerDetail[], season: number | null): Rule5Row[] {
  if (season === null) return [];
  const draft = season - 1;
  return players
    .filter(
      (p) =>
        p.contract_status === "minor_league" &&
        !on40Man(p) &&
        p.rule5_eligible_season != null &&
        p.rule5_eligible_season <= draft,
    )
    .sort((a, b) => b.roc_war.mean - a.roc_war.mean || byId(a, b))
    .slice(0, RULE5_LIST)
    .map((p) => ({ ...toRow(p), rule5_eligible_season: p.rule5_eligible_season!, newly_eligible: p.rule5_eligible_season === draft }));
}

/**
 * The StatsAPI 40-man roster when the snapshot has it. Older snapshots: payroll
 * pages list only part of a 40-man roster, so MLB service or a 40-man add also counts.
 */
function on40Man(p: PlayerDetail): boolean {
  if (p.options != null) return p.options.on_40man;
  if (p.service_time.decimal > 0 || p.level === "MLB") return true;
  const move = (p.latest_move?.description ?? "").toLowerCase();
  return move.includes("selected the contract") || move.includes("40-man");
}

function payrollRows(players: PlayerDetail[], season: number | null): PayrollRow[] {
  if (season === null) return [];
  const rows: PayrollRow[] = [];
  for (const p of players) {
    const cells: PayrollRow["seasons"] = {};
    for (const b of seasonsOf(p))
      if (b.season >= season && b.season < season + PAYROLL_YEARS && PAID_DECISIONS.includes(b.decision))
        cells[String(b.season)] = { cost_m: b.full_cost_m ?? b.cost_m, cbt_m: b.cbt_m ?? b.cost_m, status: b.status, decision: b.decision };
    if (Object.keys(cells).length)
      rows.push({ id: p.id, name: p.name, position: p.position, contract_status: p.contract_status, seasons: cells });
  }
  const first = String(season);
  return rows.sort((a, b) => (b.seasons[first]?.cost_m ?? 0) - (a.seasons[first]?.cost_m ?? 0) || byId(a, b));
}

const OPTION_RE = /^(\d{4}) (club|player|mutual|vesting) option(?: \$([\d.]+)M)?(?: \(\$([\d.]+)M buyout\))?$/;
const OPT_OUT_RE = /^(\d{4}) opt-out$/;

/** Draft-pick values: stored whole in the snapshot, served as-is. */
export function draftPicks(data: FixtureData): DraftPicksResponse {
  return data.draftPicks;
}

/** Contract decisions league-wide (see the Python `store.decision_rows`). */
export function decisions(data: FixtureData): DecisionsResponse {
  const season = nextSeason(data);
  const items: DecisionRow[] = [];
  if (season !== null) {
    for (const p of data.players.filter((x) => x.org).sort(byId)) {
      // A walk leaves an "opted-out" row with value and cost 0; treat it as no season.
      const by = new Map(seasonsOf(p).filter((b) => b.decision !== "opted-out").map((b) => [b.season, b]));
      for (const text of p.contract?.options ?? []) {
        let yr: number, kind: string, salary: number | null, buyout: number | null;
        const m = OPTION_RE.exec(text);
        if (m) {
          [yr, kind, salary, buyout] = [Number(m[1]), m[2], m[3] ? Number(m[3]) : null, Number(m[4] ?? 0)];
        } else {
          const o = OPT_OUT_RE.exec(text);
          if (!o) continue;
          yr = Number(o[1]);
          kind = "opt_out";
          buyout = null;
          salary = by.get(yr)?.cost_m ?? null;
        }
        if (yr < season) continue;
        const b = by.get(yr);
        const call = kind === "opt_out" ? (b ? "stays" : "walks") : (b?.decision ?? "moot");
        const value = b ? b.value_m : null;
        const margin =
          value !== null && salary !== null
            ? roundTo(kind === "player" || kind === "opt_out" ? salary - value : value - salary)
            : null;
        items.push({
          ...toRow(p),
          season: yr,
          kind: (kind === "opt_out" ? "opt_out" : `${kind}_option`) as DecisionRow["kind"],
          call,
          war: b ? b.war : null,
          value_m: value,
          salary_m: salary,
          buyout_m: buyout,
          margin_m: margin,
        });
      }
      const b = by.get(season);
      if (ROSTER_CONTRACTS.includes(p.contract_status) && b && b.status === "arb") {
        const thin = b.value_m <= 0 || b.cost_m >= NON_TENDER_COST_SHARE * b.value_m;
        if (b.decision === "non-tendered" || thin)
          items.push({
            ...toRow(p),
            season,
            kind: "arb",
            call: b.decision,
            war: b.war,
            value_m: b.value_m,
            salary_m: b.cost_m,
            buyout_m: null,
            margin_m: roundTo(b.value_m - b.cost_m),
          });
      }
    }
  }
  const cmp = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0);
  items.sort((a, b) => a.season - b.season || cmp(a.id, b.id) || cmp(a.kind, b.kind));
  return { next_season: season, war_dollar_rate_m: WAR_RATE_M, items };
}

export function freeAgents(data: FixtureData): FreeAgentsResponse {
  const first = nextSeason(data);
  const items = data.players
    .filter((p) => p.contract_status === "free_agent" && (p.status === "mlb" || p.status === "vet"))
    .map((p) => {
      const war =
        first === null
          ? []
          : Array.from({ length: FA_CONTRACT_YEARS }, (_, k) => roundTo(warNext(data, p.id, first + k), 2));
      let cum = 0;
      const fair = war.map((w, i) => {
        cum += w;
        return { years: i + 1, war: roundTo(cum), aav_m: roundTo((Math.max(cum, 0) * WAR_RATE_M) / (i + 1)) };
      });
      return {
        ...toRow(p),
        war_by_season: war,
        fair_contracts: fair,
        last_org: p.last_org ?? null,
        qo_eligible: p.qo_eligible ?? null,
        qo_history: p.qo_history ?? [],
        market: p.market ?? null,
      };
    })
    .sort((a, b) => b.war_3yr.mean - a.war_3yr.mean || byId(a, b));
  return { first_season: first, war_dollar_rate_m: WAR_RATE_M, items, market_model: data.market };
}

export function playerStats(data: FixtureData, id: string): PlayerStatsResponse {
  if (!data.players.some((x) => x.id === id)) throw new NotFoundError(`player ${id} not found`);
  return { player_id: id, ...(data.stats?.[id] ?? { batting: [], pitching: [] }) };
}

/** Fixtures have one snapshot, so each player's history is one point. */
export function history(data: FixtureData, id: string): HistoryResponse {
  const p = data.players.find((x) => x.id === id);
  if (!p) throw new NotFoundError(`player ${id} not found`);
  return {
    player_id: id,
    points: [
      {
        as_of_date: data.meta.as_of_date,
        model_version: data.meta.model_version,
        roc_war: p.roc_war.mean,
        war_3yr: p.war_3yr.mean,
        surplus_m: p.surplus_m.mean,
        ranks: p.ranks,
        org: p.org,
        contract_status: p.contract_status,
      },
    ],
  };
}

/* ---------------- Signals + waiver watch (mirrors api/store.py) ---------------- */

const SIGNAL_MIN_PA = 300;
const SIGNAL_MIN_IP = 60;
const SIGNAL_LIST = 25;
const AVAILABLE_DAYS = 30;

export function signals(data: FixtureData): SignalsResponse {
  const first = nextSeason(data);
  if (first === null) return { last_season: null, next_season: null, buy_low: [], sell_high: [] };
  const last = first - 1;
  const rows: SignalRow[] = [];
  for (const p of data.players) {
    if (!p.org || (p.status !== "mlb" && p.status !== "vet")) continue;
    const t = data.trajectories[p.id];
    const past = t?.past.find((x) => x.season === last);
    if (!past) continue;
    if ((past.pa ?? 0) < SIGNAL_MIN_PA && (past.ip ?? 0) < SIGNAL_MIN_IP) continue;
    const nw = t.projected.find((x) => x.season === first)?.mean ?? 0;
    rows.push({ ...toRow(p), last_war: past.war, next_war: nw, delta: roundTo(nw - past.war, 2), last_pa: past.pa, last_ip: past.ip });
  }
  const buy = [...rows].sort((a, b) => b.delta - a.delta || byId(a, b));
  const sell = [...rows].sort((a, b) => a.delta - b.delta || byId(a, b));
  return {
    last_season: last,
    next_season: first,
    buy_low: buy.filter((r) => r.delta > 0).slice(0, SIGNAL_LIST),
    sell_high: sell.filter((r) => r.delta < 0).slice(0, SIGNAL_LIST),
  };
}

export function available(data: FixtureData): AvailableResponse {
  const d = new Date(`${data.meta.as_of_date}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() - AVAILABLE_DAYS);
  const since = d.toISOString().slice(0, 10);
  const items = data.players
    .filter((p) => p.availability && p.availability.date >= since)
    .map((p) => ({ ...toRow(p), availability: p.availability! }))
    .sort((a, b) => b.war_3yr.mean - a.war_3yr.mean || byId(a, b));
  return { since, items };
}

/**
 * Optionally inflate the dataset with synthetic clones so virtualization can
 * be exercised at 1000+ rows (NEXT_PUBLIC_FIXTURE_ROWS). Clones get a
 * "#n" suffix, jittered metrics, and re-computed ranks.
 */
export function inflate(data: FixtureData, target: number): FixtureData {
  if (!target || target <= data.players.length) return data;
  const players = [...data.players];
  const trajectories = { ...data.trajectories };
  const comps = { ...data.comps };
  let n = 0;
  while (players.length < target) {
    const src = data.players[n % data.players.length];
    const k = Math.floor(n / data.players.length) + 2;
    const j = 0.7 + ((n * 7919) % 600) / 1000; // deterministic 0.7..1.3
    const scale = (b: { p10: number; p50: number; p90: number; mean: number }) => ({
      p10: Math.round(b.p10 * j * 10) / 10,
      p50: Math.round(b.p50 * j * 10) / 10,
      p90: Math.round(b.p90 * j * 10) / 10,
      mean: Math.round(b.mean * j * 10) / 10,
    });
    const id = `${src.id}-c${k}`;
    players.push({
      ...src,
      id,
      name: `${src.name} #${k}`,
      roc_war: scale(src.roc_war),
      war_3yr: scale(src.war_3yr),
      surplus_m: scale(src.surplus_m),
      surplus: { ...src.surplus, surplus_m: scale(src.surplus_m) },
    });
    trajectories[id] = { ...data.trajectories[src.id], player_id: id };
    comps[id] = { ...data.comps[src.id], player_id: id };
    n++;
  }
  for (const [key, rk] of [
    ["roc_war", "roc_war"],
    ["war_3yr", "war_3yr"],
    ["surplus_m", "surplus"],
  ] as const) {
    const order = players
      .map((_, i) => i)
      .sort(
        (a, b) =>
          players[b][key].mean - players[a][key].mean ||
          players[b].roc_war.mean - players[a].roc_war.mean ||
          players[a].id.localeCompare(players[b].id),
      );
    order.forEach((idx, i) => {
      players[idx] = { ...players[idx], ranks: { ...players[idx].ranks, [rk]: i + 1 } };
    });
  }
  const st = (s: string) => players.filter((p) => p.status === s).length;
  return {
    players,
    trajectories,
    comps,
    meta: {
      ...data.meta,
      data_updated_at: data.meta.data_updated_at ?? null,
      data_sources: data.meta.data_sources ?? [],
      season_progress: data.meta.season_progress ?? null,
      population: { total: players.length, prospect: st("prospect"), mlb: st("mlb"), vet: st("vet") },
    },
    draftPicks: data.draftPicks,
    market: data.market,
  };
}
