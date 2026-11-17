/**
 * Service-time clock for a call-up. 172 days on the active roster make one
 * service year; a club controls a player until he has six years. Super Two:
 * players in roughly the top 22% of the 2–3 year class get a fourth arb year;
 * the cutoff has sat near 2.130 (2 years, 130 days), as in value.py.
 */

export const DAYS_PER_YEAR = 172;
export const SUPER_TWO_DAYS = 2 * DAYS_PER_YEAR + 130;

export interface ServiceSeason {
  season: number;
  /** Days credited this season. */
  days: number;
  /** Service (decimal years) at the end of the season. */
  service_end: number;
  /** Status this season, from the service he starts it with. */
  status: "pre_arb" | "arb" | "free_agent";
}

export interface ServicePlan {
  seasons: ServiceSeason[];
  /** First season he can be a free agent. */
  fa_season: number;
  super_two: boolean;
  /** Seasons of club control from the call-up season on. */
  control_seasons: number;
}

/**
 * Service by season for a call-up `callupDay` days after opening day of
 * `first`, assuming he stays up for good. `startDays` is service he already
 * has. `seasonDays` is the regular season's length in days.
 */
export function servicePlan(first: number, callupDay: number, seasonDays = 186, startDays = 0): ServicePlan {
  const seasons: ServiceSeason[] = [];
  let total = startDays;
  let superTwo = false;
  for (let k = 0; k < 10; k++) {
    const season = first + k;
    const start = total;
    // Super Two is judged on service after his 2-to-3-year season.
    if (start >= 2 * DAYS_PER_YEAR && start < 3 * DAYS_PER_YEAR && start >= SUPER_TWO_DAYS) superTwo = true;
    const status: ServiceSeason["status"] =
      start >= 6 * DAYS_PER_YEAR ? "free_agent" : start >= 3 * DAYS_PER_YEAR || (superTwo && start >= 2 * DAYS_PER_YEAR) ? "arb" : "pre_arb";
    if (status === "free_agent") {
      seasons.push({ season, days: 0, service_end: start / DAYS_PER_YEAR, status });
      break;
    }
    const days = k === 0 ? Math.max(0, Math.min(DAYS_PER_YEAR, seasonDays - callupDay)) : DAYS_PER_YEAR;
    total = start + days;
    seasons.push({ season, days, service_end: total / DAYS_PER_YEAR, status });
  }
  const fa = seasons.find((s) => s.status === "free_agent")?.season ?? first + seasons.length;
  return { seasons, fa_season: fa, super_two: superTwo, control_seasons: fa - first };
}

/** "2.130" style: years.days. */
export function fmtService(years: number): string {
  const y = Math.floor(years + 1e-9);
  const d = Math.round((years - y) * DAYS_PER_YEAR);
  return `${y}.${String(d).padStart(3, "0")}`;
}

/**
 * The call-up days where the outcome changes, for a player with no service:
 * up by `fullYearBy` he banks a full year (FA a season earlier); between that
 * and `superTwoBy` he is likely Super Two; later, neither.
 */
export function thresholds(seasonDays = 186): { fullYearBy: number; superTwoBy: number } {
  return { fullYearBy: seasonDays - DAYS_PER_YEAR, superTwoBy: seasonDays - (SUPER_TWO_DAYS - 2 * DAYS_PER_YEAR) };
}
