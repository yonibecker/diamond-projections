/**
 * RankingsQuery <-> URLSearchParams. The same param names are used by the
 * API (see API_CONTRACT.md) and by the Rankings page URL, so a shared link
 * reproduces the view and the API request is just the page's own query.
 */
import type { ContractStatus, PlayerType, Position, RankingsQuery, SortKey, SortOrder, Status } from "./types";

export const POSITIONS: Position[] = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "SP", "RP", "TWP"];
export const STATUSES: Status[] = ["prospect", "mlb", "vet"];
export const CONTRACTS: ContractStatus[] = ["minor_league", "pre_arb", "arb", "guaranteed", "free_agent"];
export const SORTS: SortKey[] = ["roc_war", "war_3yr", "surplus"];

const LIST_KEYS = ["position", "org", "status", "contract"] as const;
const NUM_KEYS = ["age_min", "age_max", "service_min", "service_max"] as const;

function list<T extends string>(raw: string | null, allowed?: readonly T[]): T[] | undefined {
  if (!raw) return undefined;
  const items = raw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean) as T[];
  const ok = allowed ? items.filter((i) => allowed.includes(i)) : items;
  return ok.length ? ok : undefined;
}

function num(raw: string | null): number | undefined {
  if (raw == null || raw === "") return undefined;
  const n = Number(raw);
  return Number.isFinite(n) ? n : undefined;
}

/** Lenient parse: invalid values are dropped rather than throwing (URLs get hand-edited). */
export function parseQuery(sp: URLSearchParams): RankingsQuery {
  const q: RankingsQuery = {};
  const position = list(sp.get("position"), POSITIONS);
  if (position) q.position = position;
  const org = list(sp.get("org"));
  if (org) q.org = org.map((o) => o.toUpperCase());
  const status = list(sp.get("status"), STATUSES);
  if (status) q.status = status;
  const contract = list(sp.get("contract"), CONTRACTS);
  if (contract) q.contract = contract;
  const pt = sp.get("player_type");
  if (pt === "hitter" || pt === "pitcher") q.player_type = pt as PlayerType;
  for (const k of NUM_KEYS) {
    const v = num(sp.get(k));
    if (v !== undefined) q[k] = v;
  }
  const text = sp.get("q")?.trim();
  if (text) q.q = text;
  const sort = sp.get("sort") as SortKey | null;
  if (sort && SORTS.includes(sort)) q.sort = sort;
  const order = sp.get("order") as SortOrder | null;
  if (order === "asc" || order === "desc") q.order = order;
  const limit = num(sp.get("limit"));
  if (limit !== undefined) q.limit = limit;
  const offset = num(sp.get("offset"));
  if (offset !== undefined) q.offset = offset;
  return q;
}

/** Serialize in a stable key order. Defaults (sort=roc_war, order=desc) are omitted. */
export function serializeQuery(q: RankingsQuery, opts: { keepDefaults?: boolean } = {}): URLSearchParams {
  const sp = new URLSearchParams();
  for (const k of LIST_KEYS) {
    const v = q[k];
    if (v && v.length) sp.set(k, v.join(","));
  }
  if (q.player_type) sp.set("player_type", q.player_type);
  for (const k of NUM_KEYS) {
    const v = q[k];
    if (v !== undefined) sp.set(k, String(v));
  }
  if (q.q) sp.set("q", q.q);
  if (q.sort && (opts.keepDefaults || q.sort !== "roc_war")) sp.set("sort", q.sort);
  if (q.order && (opts.keepDefaults || q.order !== "desc")) sp.set("order", q.order);
  if (q.limit !== undefined) sp.set("limit", String(q.limit));
  if (q.offset !== undefined) sp.set("offset", String(q.offset));
  return sp;
}

/** Count of active filters (excludes sort/order/pagination), for the UI. */
export function activeFilterCount(q: RankingsQuery): number {
  let n = 0;
  for (const k of LIST_KEYS) if (q[k]?.length) n++;
  if (q.player_type) n++;
  if (q.age_min !== undefined || q.age_max !== undefined) n++;
  if (q.service_min !== undefined || q.service_max !== undefined) n++;
  if (q.q) n++;
  return n;
}
