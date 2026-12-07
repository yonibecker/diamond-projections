import { CONTRACT_LABEL } from "./labels";
import { fmtWar } from "./format";
import type { Band, Distribution, DraftPickValue, PlayerDetail } from "./types";

/** Anything a team can send: a player, a draft pick or cash. */
export interface TradeAsset {
  /** Player id, `pick:<n>` or `cash`. */
  key: string;
  kind: "player" | "pick" | "cash";
  name: string;
  /** One-line description for summaries and the share image. */
  sub: string;
  headshot_url: string | null;
  roc_war: Band;
  war_3yr: Band;
  surplus_m: Band;
  dist?: Distribution;
}

const flat = (v: number): Band => ({ p10: v, p50: v, p90: v, mean: v });

export function playerAsset(p: PlayerDetail): TradeAsset {
  return {
    key: p.id,
    kind: "player",
    name: p.name,
    sub: `${p.position} · ${p.org ?? "FA"} · ${fmtWar(p.age)} · ${CONTRACT_LABEL[p.contract_status]}`,
    headshot_url: p.headshot_url,
    roc_war: p.roc_war,
    war_3yr: p.war_3yr,
    surplus_m: p.surplus_m,
    dist: p.dist,
  };
}

export function pickAsset(v: DraftPickValue): TradeAsset {
  return {
    key: `pick:${v.pick}`,
    kind: "pick",
    name: `Pick #${v.pick}`,
    sub: `Draft pick · ${Math.round(v.p_mlb * 100)}% reach MLB`,
    headshot_url: null,
    roc_war: v.roc_war,
    war_3yr: v.war_3yr,
    surplus_m: v.surplus_m,
    dist: v.dist,
  };
}

/** Cash considerations, $M: worth its face value to the club that receives it. */
export function cashAsset(m: number): TradeAsset {
  return {
    key: "cash",
    kind: "cash",
    name: "Cash",
    sub: "Cash considerations",
    headshot_url: null,
    roc_war: flat(0),
    war_3yr: flat(0),
    surplus_m: flat(m),
    dist: { roc: [0], war3: [0], surplus_m: [m] },
  };
}

/** Summed expected values (quantiles don't add, so no ranges). */
export function assetTotals(xs: TradeAsset[]): { roc: number; war3: number; surplus: number } {
  return xs.reduce(
    (t, x) => ({ roc: t.roc + x.roc_war.mean, war3: t.war3 + x.war_3yr.mean, surplus: t.surplus + x.surplus_m.mean }),
    { roc: 0, war3: 0, surplus: 0 },
  );
}

const PAID = ["guaranteed", "controlled", "exercised", "stays", "declined"];

/** Expected salary and luxury-tax charge a set of players carries in `season`, $M. */
export function seasonCost(players: PlayerDetail[], season: number): { cost: number; cbt: number } {
  let cost = 0;
  let cbt = 0;
  for (const p of players)
    for (const b of p.surplus?.by_season ?? [])
      if (b.season === season && PAID.includes(b.decision)) {
        cost += b.cost_m;
        cbt += b.cbt_m ?? b.cost_m;
      }
  return { cost, cbt };
}

/** Small seeded PRNG (mulberry32), so the probability doesn't flicker between renders. */
export function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * P(what team 1 receives beats what it sends) on a metric, drawing each
 * asset's outcome independently from its quantile summary. null when an
 * asset has no distribution (older snapshots).
 */
export function winProbability(
  receives: { dist?: Distribution }[],
  sends: { dist?: Distribution }[],
  metric: "surplus_m" | "war3" | "roc",
  sims = 4000,
  seed = 1,
): number | null {
  const all = [...receives, ...sends];
  if (!all.length || all.some((p) => !p.dist?.[metric]?.length)) return null;
  const r = rng(seed);
  const draw = (p: { dist?: Distribution }) => {
    const q = p.dist![metric];
    return q[Math.floor(r() * q.length)];
  };
  let wins = 0;
  let ties = 0;
  for (let i = 0; i < sims; i++) {
    let net = 0;
    for (const p of receives) net += draw(p);
    for (const p of sends) net -= draw(p);
    if (net > 0) wins++;
    else if (net === 0) ties++;
  }
  return (wins + ties / 2) / sims;
}
