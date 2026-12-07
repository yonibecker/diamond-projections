#!/usr/bin/env node
/**
 * Generates FIXTURE data for the front end. Every player and comp name is
 * fictional, and every number is simulated. None of it is model output.
 *
 *   node scripts/generate-fixtures.mjs [count=150] [seed=20261112]
 *
 * Writes fixtures/{players,trajectories,comps,meta}.json, shaped exactly per
 * API_CONTRACT.md. Per-player bands come from simulated trajectory draws, so
 * p10/p50/p90 of sums are real quantiles of the summed draws.
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const COUNT = Number(process.argv[2] ?? 150);
const SEED = Number(process.argv[3] ?? 20261112);
const AS_OF = "2026-11-12";
const AS_OF_SEASON = 2026;
const RATE = 8.0;
const N_DRAWS = 400;
const OUT = join(dirname(fileURLToPath(import.meta.url)), "..", "fixtures");

/* ---------------- seeded RNG ---------------- */
function mulberry32(a) {
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = mulberry32(SEED);
const uni = (a, b) => a + (b - a) * rand();
const int = (a, b) => Math.floor(uni(a, b + 1));
const pick = (arr) => arr[Math.floor(rand() * arr.length)];
const normal = () => {
  const u = 1 - rand();
  const v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
};
const r1 = (x) => Math.round(x * 10) / 10;
const r3 = (x) => Math.round(x * 1000) / 1000;
const quantile = (sorted, q) => {
  const i = (sorted.length - 1) * q;
  const lo = Math.floor(i);
  const hi = Math.ceil(i);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
};
const band = (values) => {
  const s = [...values].sort((a, b) => a - b);
  const mean = s.reduce((t, v) => t + v, 0) / s.length;
  return { p10: r1(quantile(s, 0.1)), p50: r1(quantile(s, 0.5)), p90: r1(quantile(s, 0.9)), mean: r1(mean) };
};

/* ---------------- reference lists ---------------- */
const ORGS = [
  ["ARI", "Arizona Diamondbacks"], ["ATH", "Athletics"], ["ATL", "Atlanta Braves"],
  ["BAL", "Baltimore Orioles"], ["BOS", "Boston Red Sox"], ["CHC", "Chicago Cubs"],
  ["CHW", "Chicago White Sox"], ["CIN", "Cincinnati Reds"], ["CLE", "Cleveland Guardians"],
  ["COL", "Colorado Rockies"], ["DET", "Detroit Tigers"], ["HOU", "Houston Astros"],
  ["KCR", "Kansas City Royals"], ["LAA", "Los Angeles Angels"], ["LAD", "Los Angeles Dodgers"],
  ["MIA", "Miami Marlins"], ["MIL", "Milwaukee Brewers"], ["MIN", "Minnesota Twins"],
  ["NYM", "New York Mets"], ["NYY", "New York Yankees"], ["PHI", "Philadelphia Phillies"],
  ["PIT", "Pittsburgh Pirates"], ["SDP", "San Diego Padres"], ["SEA", "Seattle Mariners"],
  ["SFG", "San Francisco Giants"], ["STL", "St. Louis Cardinals"], ["TBR", "Tampa Bay Rays"],
  ["TEX", "Texas Rangers"], ["TOR", "Toronto Blue Jays"], ["WSN", "Washington Nationals"],
];
const FIRST = [
  "Aaron", "Adrián", "Alek", "Andrés", "Beau", "Bennett", "Brady", "Caleb", "Camilo", "Cristian",
  "Dalton", "Damián", "Darius", "Diego", "Eli", "Emilio", "Ethan", "Felipe", "Garrett", "Gavin",
  "Hayden", "Hunter", "Ignacio", "Isaac", "Jace", "Javier", "Jonah", "José", "Julián", "Kai",
  "Kenji", "Landon", "Liam", "Luis", "Marco", "Mason", "Mateo", "Miles", "Nolan", "Óscar",
  "Owen", "Rafael", "Reid", "Rhys", "Ryder", "Santiago", "Sebastián", "Tanner", "Theo", "Tomás",
  "Tyson", "Wes", "Wyatt", "Xavier", "Yeison", "Zane", "Junior", "Haruto", "Min-jun", "Cole",
];
const LAST = [
  "Abreu", "Alder", "Ashford", "Báez", "Bellamy", "Brandt", "Calloway", "Castellanos", "Crane", "Dalby",
  "Delacroix", "Duarte", "Ellery", "Espinal", "Falk", "Fenwick", "Galván", "Garrity", "Halvorsen", "Hartwell",
  "Ibáñez", "Jessup", "Kimbrough", "Kowalczyk", "Lachance", "Lindqvist", "Lowery", "Maddox", "Marlow", "Mejía",
  "Navarro", "Núñez", "Oakes", "Ortega", "Paxton", "Peña", "Quintero", "Radcliffe", "Reyna", "Rocha",
  "Sandoval", "Sato", "Sinclair", "Soriano", "Stroud", "Tatum", "Thorne", "Ueda", "Valdés", "Vance",
  "Whitlock", "Winslow", "Yates", "Zamora", "Brennan", "Cordero", "Holloway", "Kessler", "Moreau", "Pruitt",
];
const HITTER_POS = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH"];
const HITTER_W = [10, 7, 9, 9, 13, 8, 10, 9, 3];
const weighted = (items, weights) => {
  const tot = weights.reduce((a, b) => a + b, 0);
  let x = rand() * tot;
  for (let i = 0; i < items.length; i++) if ((x -= weights[i]) <= 0) return items[i];
  return items[items.length - 1];
};

const usedNames = new Set();
function fakeName() {
  for (;;) {
    const n = `${pick(FIRST)} ${pick(LAST)}`;
    if (!usedNames.has(n)) {
      usedNames.add(n);
      return n;
    }
  }
}

/* ---------------- aging + simulation ---------------- */
// Fraction of peak value at a given age (peak 27, slower decline than rise).
const aging = (age, pitcher) => {
  const peak = pitcher ? 27.5 : 27;
  const width = age < peak ? 5.5 : pitcher ? 6.5 : 7.5;
  return Math.exp(-(((age - peak) / width) ** 2));
};

/**
 * Simulate N_DRAWS forward careers. Returns per-season arrays of draws.
 * arrival: age the player first sticks in MLB (prospects), or null.
 * pSuccess: probability the player ever becomes a regular (prospects).
 */
function simulate({ ageNow, talent, sigma, pitcher, arrivalMean, pSuccess }) {
  const firstAge = Math.floor(ageNow) + 1;
  const seasons = [];
  for (let a = firstAge; a <= 42; a++) seasons.push(a);
  const draws = seasons.map(() => []);
  for (let d = 0; d < N_DRAWS; d++) {
    const success = rand() < pSuccess;
    const mult = Math.exp(sigma * normal() - (sigma * sigma) / 2);
    const endAge = Math.max(ageNow + 0.5, 36.5 + 2.6 * normal() + (talent > 4 ? 1.5 : 0));
    const arrival = arrivalMean == null ? -Infinity : arrivalMean + 1.2 * normal();
    seasons.forEach((age, i) => {
      let w = 0;
      if (age <= endAge && age >= arrival) {
        const base = success ? talent * mult : 0.35 * rand() * (rand() < 0.4 ? 1 : 0);
        const rookieRamp = arrivalMean == null ? 1 : Math.min(1, 0.45 + 0.3 * (age - arrival));
        w = base * aging(age, pitcher) * rookieRamp * (1 + 0.38 * normal());
        w = Math.max(-0.6, w);
      }
      draws[i].push(w);
    });
  }
  return { seasons, draws };
}

/* ---------------- archetypes ---------------- */
// [label, count share]
const PLAN = [
  ["prospect", 0.4],
  ["early", 0.2],
  ["peak", 0.23],
  ["vet", 0.17],
];
const LEVELS = ["DSL", "CPX", "A", "A+", "AA", "AAA"];

function makePlayer(idx, kind) {
  const id = `fx-${String(idx + 1).padStart(4, "0")}`;
  const twoWay = idx === 17;
  const pitcher = twoWay ? false : rand() < 0.44;
  const position = twoWay ? "TWP" : pitcher ? (rand() < 0.62 ? "SP" : "RP") : weighted(HITTER_POS, HITTER_W);
  const playerType = pitcher ? "pitcher" : "hitter";
  const international = rand() < 0.3;

  let ageNow, talent, sigma, arrivalMean = null, pSuccess = 1, level, debut = null, service = 0;
  if (kind === "prospect") {
    level = weighted(LEVELS, [6, 6, 12, 14, 18, 16]);
    const lvlIdx = LEVELS.indexOf(level);
    ageNow = uni(16.5 + lvlIdx * 0.9, 19.5 + lvlIdx * 1.3);
    talent = Math.exp(uni(Math.log(1.2), Math.log(5.2)));
    sigma = 0.5;
    pSuccess = Math.min(0.92, 0.22 + 0.11 * lvlIdx + 0.06 * (talent - 2));
    arrivalMean = ageNow + Math.max(0.6, 4.8 - lvlIdx * 0.85);
    if (level === "AAA" && rand() < 0.25) service = int(10, 60) / 172; // a cup of coffee
  } else {
    level = "MLB";
    const [lo, hi] = kind === "early" ? [21.5, 26.5] : kind === "peak" ? [26.5, 30.9] : [31, 38];
    ageNow = uni(lo, hi);
    talent = Math.exp(uni(Math.log(kind === "vet" ? 1.5 : 0.6), Math.log(kind === "vet" ? 7.5 : 7)));
    sigma = kind === "early" ? 0.36 : kind === "peak" ? 0.27 : 0.24;
    const debutAge = Math.min(ageNow - 0.3, uni(21.5, 25.5));
    debut = AS_OF_SEASON - Math.floor(ageNow - debutAge);
    const years = AS_OF_SEASON - debut + 1;
    service = Math.min(years, Math.max(0.6, years - uni(0.1, 1.2)));
    if (kind === "vet") service = Math.max(6, service);
    else service = Math.min(5.9, service);
  }
  if (position === "RP") talent *= 0.38;
  if (twoWay) talent = 7.5;

  const svYears = Math.floor(service);
  const svDays = Math.min(171, Math.round((service - svYears) * 172));
  const serviceTime = {
    years: svYears,
    days: svDays,
    decimal: r3(svYears + svDays / 172),
    display: `${svYears}.${String(svDays).padStart(3, "0")}`,
  };

  const sim = simulate({ ageNow, talent, sigma, pitcher, arrivalMean, pSuccess });
  const nextSeason = AS_OF_SEASON + 1;
  const seasonOf = (i) => nextSeason + i;

  /* ---- contract ---- */
  const faEligible = (() => {
    if (kind === "prospect") return nextSeason + 6 + Math.max(0, Math.round(arrivalMean - ageNow));
    return nextSeason + Math.ceil(Math.max(0, 6 - serviceTime.decimal));
  })();
  let contractStatus;
  let guaranteedThrough = null;
  let aav = null;
  const options = [];
  if (kind === "prospect") contractStatus = level === "AAA" && rand() < 0.5 ? "pre_arb" : "minor_league";
  else if (kind === "vet") contractStatus = rand() < 0.2 ? "free_agent" : "guaranteed";
  else if (serviceTime.decimal >= 3) contractStatus = rand() < 0.45 ? "guaranteed" : "arb";
  else contractStatus = rand() < 0.15 ? "guaranteed" : "pre_arb";

  if (contractStatus === "guaranteed") {
    const len = kind === "vet" ? int(1, 6) : int(3, 8);
    guaranteedThrough = AS_OF_SEASON + len;
    const p50Peak = Math.max(...sim.draws.slice(0, 3).map((d) => quantile([...d].sort((a, b) => a - b), 0.5)));
    aav = r1(Math.max(1.5, Math.min(45, (kind === "vet" ? 7.5 : 5.5) * Math.max(0.6, p50Peak) * uni(0.8, 1.5))));
    if (rand() < 0.3) options.push(`${guaranteedThrough + 1} club option $${r1(aav * 0.9)}M`);
  }

  // Surplus horizon: seasons the current club controls.
  let horizonThrough;
  if (contractStatus === "free_agent") horizonThrough = AS_OF_SEASON;
  else if (contractStatus === "guaranteed") horizonThrough = guaranteedThrough;
  else horizonThrough = faEligible - 1;
  const nHorizon = Math.max(0, horizonThrough - AS_OF_SEASON);

  // Expected cost per horizon season.
  const medianByYear = sim.draws.map((d) => quantile([...d].sort((a, b) => a - b), 0.5));
  let cost = 0;
  for (let i = 0; i < nHorizon; i++) {
    const season = seasonOf(i);
    if (contractStatus === "guaranteed") cost += aav;
    else {
      const yearsToFa = faEligible - season; // 1..6
      if (yearsToFa <= 3) {
        const arbPct = [0.6, 0.4, 0.25][yearsToFa - 1];
        cost += Math.max(0.9, arbPct * RATE * Math.max(0, medianByYear[i] ?? 0));
      } else cost += 0.8;
    }
  }
  cost = r1(cost);

  /* ---- bands from summed draws ---- */
  const sumOver = (n) =>
    Array.from({ length: N_DRAWS }, (_, d) => sim.draws.slice(0, n).reduce((s, yr) => s + yr[d], 0));
  const rocDraws = sumOver(sim.draws.length);
  const y3Draws = sumOver(3);
  const horizonDraws = sumOver(nHorizon);
  const surplusDraws = horizonDraws.map((w) => w * RATE - cost);

  const projected = [];
  sim.seasons.forEach((age, i) => {
    const b = band(sim.draws[i]);
    const active = sim.draws[i].filter((w) => w !== 0).length / N_DRAWS;
    projected.push({ season: seasonOf(i), age, ...b, p_active: Math.round(active * 100) / 100 });
  });
  while (projected.length > 1 && projected.at(-1).p50 === 0 && projected.at(-1).p90 === 0) projected.pop();

  /* ---- past MLB seasons ---- */
  const past = [];
  if (debut != null) {
    const birthYearAge = ageNow - (AS_OF_SEASON - debut);
    for (let s = debut; s <= AS_OF_SEASON; s++) {
      const age = Math.floor(birthYearAge + (s - debut));
      const partial = s === debut ? uni(0.2, 0.7) : s === 2020 ? 0.37 : uni(0.75, 1.05);
      const war = r1(talent * aging(age, pitcher) * partial * (1 + 0.35 * normal()));
      const pa = pitcher ? null : Math.round(620 * partial);
      const ip = pitcher ? r1((position === "RP" ? 66 : 175) * partial) : null;
      past.push({ season: s, age, war, pa: twoWay ? 600 : pa, ip: twoWay ? 120 : ip });
    }
  }

  /* ---- identity ---- */
  const asOf = new Date(`${AS_OF}T00:00:00Z`);
  const birth = new Date(asOf.getTime() - ageNow * 365.2425 * 86400000);
  const birthDate = birth.toISOString().slice(0, 10);
  const drafted = !international && rand() < 0.92;
  const draftYear = drafted
    ? Math.min(AS_OF_SEASON, birth.getUTCFullYear() + (rand() < 0.45 ? 18 : 21))
    : null;
  const round = drafted ? weighted([1, 2, 3, 4, 5, 8, 12, 18], [30, 15, 10, 8, 8, 10, 10, 9]) : null;
  const org = contractStatus === "free_agent" ? null : pick(ORGS)[0];

  let modelSource = "mlb";
  let mlbWeight = 1;
  if (kind === "prospect") {
    modelSource = "prospect";
    mlbWeight = 0;
  } else if (serviceTime.decimal < 2.5) {
    modelSource = "blend";
    mlbWeight = r3(Math.min(0.95, 0.25 + serviceTime.decimal / 3));
  }

  const row = {
    id,
    name: fakeName(),
    position,
    player_type: playerType,
    age: r1(ageNow),
    org,
    level,
    status: kind === "prospect" ? "prospect" : kind === "vet" ? "vet" : "mlb",
    contract_status: contractStatus,
    service_time: serviceTime,
    ranks: { roc_war: 0, war_3yr: 0, surplus: 0 },
    rank_delta: null,
    roc_war: band(rocDraws),
    war_3yr: band(y3Draws),
    surplus_m: band(surplusDraws),
    model_source: modelSource,
  };

  const detail = {
    ...row,
    bats: pitcher ? pick(["R", "R", "L"]) : pick(["R", "R", "L", "L", "S"]),
    throws: pitcher ? pick(["R", "R", "R", "L"]) : pick(["R", "R", "R", "L"]),
    birth_date: birthDate,
    height_in: int(69, 78),
    weight_lb: int(170, 245),
    draft: drafted ? { year: draftYear, round, pick: (round - 1) * 30 + int(1, 30) } : null,
    international,
    debut_season: debut,
    career_war: r1(past.reduce((s, p) => s + p.war, 0)),
    contract: {
      status: contractStatus,
      guaranteed_remaining_m:
        contractStatus === "guaranteed" ? r1(aav * (guaranteedThrough - AS_OF_SEASON)) : 0,
      guaranteed_through: guaranteedThrough,
      aav_m: aav,
      fa_eligible_season: contractStatus === "free_agent" ? null : faEligible,
      options,
    },
    surplus: {
      horizon_war: band(horizonDraws),
      value_m: band(horizonDraws.map((w) => w * RATE)),
      cost_m: cost,
      surplus_m: row.surplus_m,
      horizon_through: horizonThrough,
      war_dollar_rate_m: RATE,
    },
    mlb_model_weight: mlbWeight,
  };

  /* ---- comps ---- */
  const K = 30;
  const sims = [];
  let s = uni(0.9, 0.97);
  for (let i = 0; i < K; i++) {
    sims.push(r3(s));
    s -= uni(0.004, 0.018);
  }
  const wRaw = sims.map((x) => x ** 6);
  const wTot = wRaw.reduce((a, b) => a + b, 0);
  const comps = sims.slice(0, 15).map((sim, i) => {
    const matchAge = Math.max(17, Math.round(ageNow + normal() * 0.6));
    const matchSeason = int(1997, kind === "prospect" ? 2016 : 2022);
    const debutSeason = kind === "prospect" ? matchSeason + int(1, 4) : matchSeason - Math.max(0, matchAge - int(21, 25));
    const bust = rand() < 1 - (kind === "prospect" ? pSuccess : 0.95);
    const outcome = bust ? r1(uni(-0.5, 1.5)) : r1(Math.max(0, row.roc_war.p50 * Math.exp(0.45 * normal())));
    const active = matchSeason > 2012 && rand() < 0.6;
    return {
      comp_id: `fxh-${id.slice(3)}-${String(i + 1).padStart(2, "0")}`,
      name: `${pick(FIRST)} ${pick(LAST)}`,
      debut_season: debutSeason,
      final_season: active ? null : Math.min(AS_OF_SEASON, matchSeason + int(2, 14)),
      match_age: matchAge,
      match_season: matchSeason,
      outcome_war: outcome,
      outcome_censored: active,
      similarity: sim,
      weight: r3(wRaw[i] / wTot),
    };
  });

  return {
    detail,
    trajectory: { player_id: id, past, projected },
    comps: { player_id: id, model_source: modelSource === "blend" ? (mlbWeight >= 0.5 ? "mlb" : "prospect") : modelSource, k: K, comps },
  };
}

/* ---------------- build ---------------- */
const kinds = [];
PLAN.forEach(([k, share]) => {
  for (let i = 0; i < Math.round(COUNT * share); i++) kinds.push(k);
});
while (kinds.length < COUNT) kinds.push("prospect");
kinds.length = COUNT;
// Shuffle so ids don't encode archetype.
for (let i = kinds.length - 1; i > 0; i--) {
  const j = Math.floor(rand() * (i + 1));
  [kinds[i], kinds[j]] = [kinds[j], kinds[i]];
}

const built = kinds.map((k, i) => makePlayer(i, k));
const players = built.map((b) => b.detail);

// 40-man and options, from the index (no RNG, so nothing else shifts):
// everyone under club control, plus every third AAA prospect.
players.forEach((p, i) => {
  const on40 = ["pre_arb", "arb", "guaranteed"].includes(p.contract_status) || (p.level === "AAA" && i % 3 === 0);
  const optionable = p.service_time.decimal < 5;
  const nUsed = on40 && optionable ? i % 4 : 0;
  const used = Array.from({ length: nUsed }, (_, k) => 2026 - nUsed + 1 + k);
  p.options = { on_40man: on40, used, left: 3 - used.length, optionable };
});

// Market AAV for MLB free agents from a made-up curve and a stand-in for
// weighted recent WAR (a third of the next-3 mean; no RNG).
const MARKET = { n_deals: 70, first_seasons: [2022, 2027], min_wwar: 0.5, intercept_m: 8.5, per_war_m: 4.75 };
players.forEach((p) => {
  if (p.contract_status !== "free_agent" || p.status === "prospect") return;
  const wwar = Math.round((p.war_3yr.mean / 3) * 100) / 100;
  p.market =
    wwar >= MARKET.min_wwar ? { wwar, aav_m: Math.round((MARKET.intercept_m + MARKET.per_war_m * wwar) * 10) / 10 } : null;
});

// Qualifying-offer history: every fourth MLB free agent (by id order) got
// one, declined, from his last club (or BOS); no RNG.
players
  .filter((p) => p.contract_status === "free_agent" && p.status !== "prospect")
  .forEach((p, i) => {
    p.qo_history = i % 4 === 0 ? [{ offseason: 2023, club: p.last_org ?? "BOS", decision: "rejected" }] : [];
    if (p.qo_history.length) p.qo_eligible = false;
  });

// Ranks over the full population, desc by mean, ties by roc_war mean then id.
const rankBy = (key) => {
  const sorted = [...players].sort(
    (a, b) => b[key].mean - a[key].mean || b.roc_war.mean - a.roc_war.mean || a.id.localeCompare(b.id),
  );
  sorted.forEach((p, i) => {
    const rk = key === "surplus_m" ? "surplus" : key;
    p.ranks[rk] = i + 1;
  });
};
rankBy("roc_war");
rankBy("war_3yr");
rankBy("surplus_m");
players.forEach((p) => {
  p.rank_delta = rand() < 0.06 ? null : Math.round(normal() * 3.5);
});

const trajectories = Object.fromEntries(built.map((b) => [b.detail.id, b.trajectory]));
const comps = Object.fromEntries(built.map((b) => [b.detail.id, b.comps]));
const count = (s) => players.filter((p) => p.status === s).length;
const meta = {
  api_version: "v1",
  model_version: "3.0.0-fixture",
  as_of_date: AS_OF,
  generated_at: "2026-11-12T12:00:00Z",
  war_dollar_rate_m: RATE,
  pool: { first_debut_season: 1995, last_debut_season: 2016, n_mlb_rows: 0, n_prospect_rows: 0 },
  population: { total: players.length, prospect: count("prospect"), mlb: count("mlb"), vet: count("vet") },
  validation: [
    { label: "RoC fWAR RMSE — MLB model (walk-forward)", value: null, note: "Phase 1 pending" },
    { label: "Next-3-yr fWAR RMSE — MLB model", value: null, note: "Phase 1 pending" },
    { label: "p10–p90 coverage (target 80%)", value: null, note: "Phase 2 pending" },
    { label: "P(MLBer) AUC — prospect model, hitters", value: 0.923, note: "Honest e2e, as_of=2018" },
    { label: "P(MLBer) AUC — prospect model, pitchers", value: 0.935, note: "Honest e2e, as_of=2018" },
  ],
  is_fixture: true,
};

// /draft-picks: a smooth made-up curve (no RNG, so the other fixtures don't
// shift). Each pick is a bust share at -$1.5M plus an exponential upside.
const QS = Array.from({ length: 50 }, (_, i) => 0.01 + (0.98 * i) / 49);
function pickDist(mean, bust, floor) {
  const up = (mean - bust * floor) / (1 - bust);
  return QS.map((u) => r1(u < bust ? floor : -up * Math.log(1 - (u - bust) / (1 - bust + 1e-9))));
}
function bandOf(q, mean) {
  const at = (u) => q[Math.round(((u - 0.01) / 0.98) * 49)];
  return { p10: at(0.1), p50: at(0.5), p90: at(0.9), mean: r1(mean) };
}
const draftPicks = {
  drafts: [2005, 2015],
  bonus_drafts: [2019, 2024],
  data_through: 2026,
  items: Array.from({ length: 80 }, (_, i) => {
    const pick = i + 1;
    const pMlb = Math.min(1, 0.45 + 0.55 * pick ** -0.35);
    const bust = Math.max(0.3, 1 - pMlb + 0.15);
    const sur = 80 * pick ** -0.55 - 4;
    const roc = 30 * pick ** -0.6;
    const war3 = Math.max(0, 4 * pick ** -0.9 - 0.05);
    const dist = { roc: pickDist(roc, bust, 0), war3: pickDist(war3, bust, 0), surplus_m: pickDist(sur, bust, -1.5) };
    return {
      pick,
      n: 30 + 2 * pick,
      bonus_m: Math.round((8 * pick ** -0.45) * 100) / 100,
      p_mlb: Math.round(pMlb * 1000) / 1000,
      surplus_m: bandOf(dist.surplus_m, sur),
      roc_war: bandOf(dist.roc, roc),
      war_3yr: bandOf(dist.war3, war3),
      dist,
    };
  }),
};

mkdirSync(OUT, { recursive: true });
const write = (name, data) => writeFileSync(join(OUT, name), JSON.stringify(data) + "\n");
write("players.json", players);
write("trajectories.json", trajectories);
write("comps.json", comps);
write("meta.json", meta);
write("draft_picks.json", draftPicks);
write("market.json", MARKET);
writeFileSync(
  join(OUT, "README.md"),
  `# Fixture data — NOT real projections

Generated by \`npm run fixtures\` (\`scripts/generate-fixtures.mjs\`, seed ${SEED}).
All ${players.length} players and every comp are **fictional names with simulated
numbers**. The shapes match \`API_CONTRACT.md\` exactly. The UI serves these
whenever \`NEXT_PUBLIC_API_URL\` is unset and shows a "Fixture data" badge.
`,
);
console.log(`wrote ${players.length} players to ${OUT}`, meta.population);
