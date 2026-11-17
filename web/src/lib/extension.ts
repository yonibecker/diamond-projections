import type { SeasonValue } from "./types";

const PAID = ["guaranteed", "controlled", "exercised", "stays", "declined"];

export interface ExtensionRow {
  years: number;
  /** Σ mean WAR over the extension window. */
  war: number;
  /** Market value of that WAR, $M. */
  value_m: number;
  /** Surplus the club keeps over the window without an extension, $M. */
  status_quo_surplus_m: number;
  /** Club's expected salary obligations over the window without an extension, $M. */
  status_quo_cost_m: number;
  /** Seasons in the window past the end of club control (free-agent years bought out). */
  fa_years: number;
  /**
   * AAV at which the extension leaves the club's expected surplus unchanged, $M.
   * It also equals the player's expected pay without a deal (controlled
   * salaries, then market value for free-agent years): on expected values
   * both sides are indifferent here, and a deal below it trades the player's
   * upside for guaranteed money.
   */
  break_even_aav_m: number;
}

/**
 * Extension math on expected values. `war` is mean WAR by season starting at
 * `first`; `bySeason` is the status-quo surplus breakdown (controlled seasons
 * only; seasons after control ends are free agency, priced at market).
 */
export function extensionTable(
  war: number[],
  bySeason: SeasonValue[],
  first: number,
  rate = 8,
  maxYears = 8,
): ExtensionRow[] {
  const rows: ExtensionRow[] = [];
  let cumWar = 0;
  let sqSurplus = 0;
  let sqCost = 0;
  let faYears = 0;
  // Control ends at the first season with no paid row (non-tender, opt-out, FA).
  let controlled = true;
  for (let k = 0; k < maxYears; k++) {
    const season = first + k;
    const w = war[k] ?? 0;
    cumWar += w;
    const b = bySeason.find((x) => x.season === season);
    if (controlled && b && PAID.includes(b.decision)) {
      sqSurplus += b.surplus_m;
      sqCost += b.cost_m;
    } else {
      controlled = false;
      faYears += 1;
    }
    const n = k + 1;
    const value = cumWar * rate;
    rows.push({
      years: n,
      war: cumWar,
      value_m: value,
      status_quo_surplus_m: sqSurplus,
      status_quo_cost_m: sqCost,
      fa_years: faYears,
      break_even_aav_m: (value - sqSurplus) / n,
    });
  }
  return rows;
}

/** Surplus gain (vs the status quo) of an extension at `aav` for `years`. */
export function extensionGain(row: ExtensionRow, aav: number): number {
  return row.value_m - row.years * aav - row.status_quo_surplus_m;
}

export interface ExtensionSeason {
  season: number;
  /** What the season is without a deal. */
  status: "pre_arb" | "arb" | "guaranteed" | "free_agent";
  war: number;
  /** Market value of the season's WAR, $M. */
  value_m: number;
  /** Club's expected salary without a deal ($M), or null once he'd be a free agent. */
  cost_m: number | null;
}

/** Season-by-season view of an extension window, for the explanation table. */
export function extensionSeasons(
  war: number[],
  bySeason: SeasonValue[],
  first: number,
  years: number,
  rate = 8,
): ExtensionSeason[] {
  const out: ExtensionSeason[] = [];
  let controlled = true;
  for (let k = 0; k < years; k++) {
    const season = first + k;
    const w = war[k] ?? 0;
    const b = bySeason.find((x) => x.season === season);
    if (controlled && b && PAID.includes(b.decision)) {
      const status = b.status === "arb" || b.status === "pre_arb" || b.status === "guaranteed" ? b.status : "arb";
      out.push({ season, status, war: w, value_m: w * rate, cost_m: b.cost_m });
    } else {
      controlled = false;
      out.push({ season, status: "free_agent", war: w, value_m: Math.max(w, 0) * rate, cost_m: null });
    }
  }
  return out;
}
