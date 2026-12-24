#!/usr/bin/env node
/**
 * Made-up career stat lines for the fixture players: fixtures/stats.json,
 * the /players/{id}/stats bodies by player id. No RNG: numbers come from a
 * hash of the id and season, so a rerun writes the same file.
 *
 *   node scripts/generate-stats-fixture.mjs
 */
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const DIR = join(dirname(fileURLToPath(import.meta.url)), "..", "fixtures");
const read = (f) => JSON.parse(readFileSync(join(DIR, f), "utf8"));
const AS_OF_SEASON = 2026;
const LEVELS = ["DSL", "CPX", "A", "A+", "AA", "AAA"];

/** 0–1 from a string (FNV-1a). */
function h(s) {
  let x = 2166136261;
  for (const c of s) x = Math.imul(x ^ c.charCodeAt(0), 16777619);
  return ((x >>> 0) % 10007) / 10007;
}
const r = (x, d) => Number(x.toFixed(d));

function batting(key, base, pa, war) {
  const u = (k) => h(`${key}${k}`);
  const avg = 0.225 + 0.075 * u("avg");
  const bb = 0.05 + 0.08 * u("bb");
  return {
    ...base, pa, avg: r(avg, 3), obp: r(avg * (1 - bb) + bb + 0.008, 3), slg: r(avg + 0.09 + 0.15 * u("iso"), 3),
    hr: Math.round(pa * (0.01 + 0.04 * u("hr"))), sb: Math.round(pa * 0.05 * u("sb")), cs: Math.round(pa * 0.012 * u("cs")),
    bb_pct: r(bb, 4), k_pct: r(0.14 + 0.14 * u("k"), 4),
    mlb_eq: base.level === "MLB" ? null : r(0.24 + 0.09 * u("eq"), 3),
    wrc_plus: base.level === "MLB" ? Math.round(75 + 70 * u("wrc")) : null, war,
  };
}
function pitching(key, base, outs, war, starter) {
  const u = (k) => h(`${key}${k}`);
  const ip = outs / 3;
  const g = starter ? Math.max(1, Math.round(ip / 5.3)) : Math.max(1, Math.round(ip));
  return {
    ...base, g, gs: starter ? g : 0, sv: starter ? 0 : Math.round(10 * u("sv")),
    ip: Math.floor(outs / 3) + (outs % 3) / 10, era: r(2.6 + 2.4 * u("era"), 2), whip: r(1 + 0.45 * u("whip"), 2),
    k9: r(7 + 5 * u("k"), 1), bb9: r(2 + 2.5 * u("bb"), 1), hr9: r(0.5 + u("hr"), 1), fip: r(2.8 + 2 * u("fip"), 2),
    mlb_eq: base.level === "MLB" ? null : r(3.6 + 2.4 * u("eq"), 2), war,
  };
}

const traj = read("trajectories.json");
const out = {};
for (const p of read("players.json")) {
  const pitcher = p.player_type === "pitcher";
  const lines = [];
  const add = (year, level, age, vol, war) => {
    const key = `${p.id}:${year}:${level}`;
    const base = { year, level, age, teams: [level === "MLB" ? (p.org ?? "FA") : `${p.org ?? "FA"} ${level} affiliate`] };
    lines.push(pitcher ? pitching(key, base, vol, war, p.position === "SP") : batting(key, base, vol, war));
  };
  const past = traj[p.id].past;
  for (const s of past)
    add(s.season, "MLB", s.age, pitcher ? Math.max(1, Math.round((s.ip ?? 1) * 3)) : Math.max(1, s.pa ?? 1), s.war);
  // The climb: one level a season, ending at his level (or AAA the year before the debut).
  const top = p.level === "MLB" ? 5 : LEVELS.indexOf(p.level);
  const lastYear = past.length ? past[0].season - 1 : AS_OF_SEASON;
  const lastAge = past.length ? past[0].age - 1 : Math.floor(p.age);
  for (let i = 0; i <= Math.min(top, 3) && lastAge - i >= 17; i++) {
    const v = h(`${p.id}:${i}:vol`);
    add(lastYear - i, LEVELS[top - i], lastAge - i, pitcher ? Math.round(90 + 300 * v) : Math.round(140 + 380 * v), null);
  }
  lines.sort((a, b) => b.year - a.year);
  out[p.id] = { batting: pitcher ? [] : lines, pitching: pitcher ? lines : [] };
}
writeFileSync(join(DIR, "stats.json"), JSON.stringify(out) + "\n");
console.log(`wrote stats.json (${Object.keys(out).length} players)`);
