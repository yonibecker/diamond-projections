import { rng } from "./trade";
import type { SeasonProgress } from "./types";

/** MLB divisions (2026 alignment), in the snapshot's org codes. */
export const DIVISIONS: { league: "AL" | "NL"; name: string; orgs: string[] }[] = [
  { league: "AL", name: "AL East", orgs: ["BAL", "BOS", "NYY", "TB", "TOR"] },
  { league: "AL", name: "AL Central", orgs: ["CLE", "CWS", "DET", "KC", "MIN"] },
  { league: "AL", name: "AL West", orgs: ["ATH", "HOU", "LAA", "SEA", "TEX"] },
  { league: "NL", name: "NL East", orgs: ["ATL", "MIA", "NYM", "PHI", "WSH"] },
  { league: "NL", name: "NL Central", orgs: ["CHC", "CIN", "MIL", "PIT", "STL"] },
  { league: "NL", name: "NL West", orgs: ["ARI", "COL", "LAD", "SD", "SF"] },
];

export const GAMES = 162;
/** Spread of a club's season win total around its projection: game-to-game luck (~6.4 wins) plus projection error. */
export const WIN_SD = 8;
/** WIN_SD split: game-to-game luck shrinks with √(share left), projection error with the share left. */
const LUCK_SD = 6.4;
const TALENT_SD = Math.sqrt(WIN_SD ** 2 - LUCK_SD ** 2);
const SIMS = 10_000;

export interface Standing {
  org: string;
  war: number;
  wins: number;
  /** Share of simulated seasons in which the club wins its division / makes the 12-team playoff. */
  p_division: number;
  p_playoffs: number;
}

/**
 * Projected wins from rostered WAR, centred on .500: each club gets 81 wins
 * plus its WAR above the league average. 1 WAR ≈ 1 win; centring keeps the
 * league at 2,430 wins even while free agents are unsigned (their WAR is on
 * no roster yet). Playoff odds come from seeded simulations: each club's
 * wins ~ Normal(projection, WIN_SD); the three division winners and the
 * three best other records in each league make it.
 *
 * With the season underway (`progress`), wins already banked count as they
 * are and only the games left are projected and simulated.
 */
export function standings(
  teams: { org: string; roster_war_next: number }[],
  progress: SeasonProgress | null = null,
  seed = 7,
): Standing[] {
  const known = teams.filter((t) => DIVISIONS.some((d) => d.orgs.includes(t.org)));
  if (!known.length) return [];
  const mean = known.reduce((a, t) => a + t.roster_war_next, 0) / known.length;
  const share = new Map(
    known.map((t) => {
      const rec = progress?.records[t.org];
      return [t.org, rec ? Math.max(0, 1 - (rec[0] + rec[1]) / GAMES) : 1];
    }),
  );
  const proj = new Map(
    known.map((t) => {
      const full = GAMES / 2 + (t.roster_war_next - mean);
      return [t.org, (progress?.records[t.org]?.[0] ?? 0) + full * share.get(t.org)!];
    }),
  );
  const sd = (org: string) => {
    const s = share.get(org)!;
    return Math.sqrt(LUCK_SD ** 2 * s + (TALENT_SD * s) ** 2);
  };
  const div = new Map<string, number>();
  const po = new Map<string, number>();
  const r = rng(seed);
  const normal = () => {
    // Box-Muller
    const u = Math.max(r(), 1e-12);
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
  };
  for (let i = 0; i < SIMS; i++) {
    const w = new Map([...proj].map(([o, m]) => [o, m + sd(o) * normal()]));
    for (const league of ["AL", "NL"] as const) {
      const winners: string[] = [];
      for (const d of DIVISIONS.filter((x) => x.league === league)) {
        const orgs = d.orgs.filter((o) => w.has(o));
        if (!orgs.length) continue;
        const best = orgs.reduce((a, b) => (w.get(b)! > w.get(a)! ? b : a));
        winners.push(best);
        div.set(best, (div.get(best) ?? 0) + 1);
      }
      const rest = DIVISIONS.filter((x) => x.league === league)
        .flatMap((d) => d.orgs)
        .filter((o) => w.has(o) && !winners.includes(o))
        .sort((a, b) => w.get(b)! - w.get(a)!)
        .slice(0, 3);
      for (const o of [...winners, ...rest]) po.set(o, (po.get(o) ?? 0) + 1);
    }
  }
  return known.map((t) => ({
    org: t.org,
    war: t.roster_war_next,
    wins: proj.get(t.org)!,
    p_division: (div.get(t.org) ?? 0) / SIMS,
    p_playoffs: (po.get(t.org) ?? 0) / SIMS,
  }));
}
