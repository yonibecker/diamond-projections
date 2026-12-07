import type { PlayerDetail } from "./types";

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
 * player's outcome independently from his quantile summary. null when a
 * player has no distribution (older snapshots).
 */
export function winProbability(
  receives: PlayerDetail[],
  sends: PlayerDetail[],
  metric: "surplus_m" | "war3" | "roc",
  sims = 4000,
  seed = 1,
): number | null {
  const all = [...receives, ...sends];
  if (!all.length || all.some((p) => !p.dist?.[metric]?.length)) return null;
  const r = rng(seed);
  const draw = (p: PlayerDetail) => {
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
