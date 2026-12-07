/** Trade finder: packages from one club that pay fair surplus value for a target elsewhere. */

export interface Asset {
  id: string;
  position: string;
  surplus: number;
  war3: number;
  /** On the club's projected MLB roster (vs a prospect). */
  roster: boolean;
}

export interface Package {
  ids: string[];
  surplus: number;
  war3: number;
  /** Players in the package at a position where the partner is below the league median. */
  fits: number;
  score: number;
}

/** Most players per package, and how many of the club's assets are searched. */
export const MAX_PLAYERS = 3;
export const MAX_ASSETS = 40;
/** A package may pay up to this share above the target's surplus, plus a flat $M. */
export const OVERPAY_SHARE = 0.25;
export const OVERPAY_FLAT_M = 3;
// Score weights, $M-equivalent: each player beyond the first, each fit with
// the partner's needs (a bonus), and each 3-yr WAR the club gives up from its
// own MLB roster (prospects cost none, so they're preferred at equal value).
const PER_EXTRA_PLAYER = 3;
const PER_FIT = 4;
const PER_ROSTER_WAR3 = 1;

/**
 * The best package (lowest score) from `assets` whose total surplus is at
 * least the target's and at most OVERPAY_SHARE + OVERPAY_FLAT_M above it,
 * or null if none qualifies. Score = overpay + extra players + roster WAR
 * given up − fits.
 */
export function bestPackage(
  target: number,
  assets: Asset[],
  partnerNeeds: Set<string>,
  maxPlayers = MAX_PLAYERS,
): Package | null {
  const need = Math.max(target, 0);
  const cap = need * (1 + OVERPAY_SHARE) + OVERPAY_FLAT_M;
  const pool = [...assets]
    .filter((a) => a.surplus > 0)
    .sort((a, b) => b.surplus - a.surplus || (a.id < b.id ? -1 : 1))
    .slice(0, MAX_ASSETS);
  let best: Package | null = null;
  const consider = (xs: Asset[]) => {
    const surplus = xs.reduce((s, a) => s + a.surplus, 0);
    if (surplus < need || surplus > cap) return;
    const fits = xs.filter((a) => partnerNeeds.has(a.position)).length;
    const rosterWar = xs.filter((a) => a.roster).reduce((s, a) => s + Math.max(a.war3, 0), 0);
    const score = surplus - need + PER_EXTRA_PLAYER * (xs.length - 1) + PER_ROSTER_WAR3 * rosterWar - PER_FIT * fits;
    if (!best || score < best.score - 1e-9) {
      best = { ids: xs.map((a) => a.id), surplus, war3: xs.reduce((s, a) => s + a.war3, 0), fits, score };
    }
  };
  const n = pool.length;
  for (let i = 0; i < n; i++) {
    consider([pool[i]]);
    if (maxPlayers < 2) continue;
    for (let j = i + 1; j < n; j++) {
      consider([pool[i], pool[j]]);
      if (maxPlayers < 3) continue;
      for (let k = j + 1; k < n; k++) consider([pool[i], pool[j], pool[k]]);
    }
  }
  return best;
}
