/**
 * In-process implementation of API_CONTRACT.md over the bundled fixtures.
 * This is the reference for filter/sort/pagination semantics; Phase 4's
 * FastAPI should produce byte-for-byte the same shapes.
 *
 * Pure functions over a dataset so they're unit-testable without the JSON.
 */
import type {
  CompsResponse,
  FiltersResponse,
  HistoryResponse,
  MetaResponse,
  PlayerDetail,
  RankingRow,
  RankingsQuery,
  RankingsResponse,
  SortKey,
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
  };
}

export function teams(data: FixtureData): TeamsResponse {
  const season = nextSeason(data);
  const byOrg = new Map<string, PlayerDetail[]>();
  for (const p of data.players) if (p.org) byOrg.set(p.org, [...(byOrg.get(p.org) ?? []), p]);
  const items = [...byOrg.entries()].map(([org, ps]) => summary(data, org, ps, season));
  items.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  return { next_season: season, items };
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
    summary: summary(data, code, players, season),
    roster: roster.map(({ p, w }) => ({ ...toRow(p), war_next: roundTo(w, 2) })),
    prospects: farm(players).map(toRow),
  };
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
      population: { total: players.length, prospect: st("prospect"), mlb: st("mlb"), vet: st("vet") },
    },
  };
}
