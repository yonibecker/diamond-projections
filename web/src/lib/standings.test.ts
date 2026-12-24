import { describe, expect, it } from "vitest";
import { DIVISIONS, GAMES, standings } from "./standings";

const teams = DIVISIONS.flatMap((d) => d.orgs).map((org, i) => ({ org, roster_war_next: 15 + i }));

describe("standings", () => {
  it("centres the league on .500 and keeps 1 WAR = 1 win", () => {
    const s = standings(teams);
    expect(s).toHaveLength(30);
    expect(s.reduce((a, t) => a + t.wins, 0)).toBeCloseTo((GAMES / 2) * 30, 6);
    const by = Object.fromEntries(s.map((t) => [t.org, t]));
    expect(by.BOS.wins - by.BAL.wins).toBeCloseTo(1, 6);
  });

  it("hands out 6 division titles and 12 playoff spots per season", () => {
    const s = standings(teams);
    expect(s.reduce((a, t) => a + t.p_division, 0)).toBeCloseTo(6, 6);
    expect(s.reduce((a, t) => a + t.p_playoffs, 0)).toBeCloseTo(12, 6);
    const best = s.reduce((a, b) => (b.wins > a.wins ? b : a));
    const worst = s.reduce((a, b) => (b.wins < a.wins ? b : a));
    expect(best.p_playoffs).toBeGreaterThan(worst.p_playoffs);
  });

  it("is deterministic for a seed and ignores unknown orgs", () => {
    expect(standings(teams)).toEqual(standings(teams));
    expect(standings([...teams, { org: "XXX", roster_war_next: 99 }])).toHaveLength(30);
  });
});

describe("standings in season", () => {
  const progress = (w: number, l: number) => ({
    season: 2027,
    remaining: 1 - (w + l) / GAMES,
    records: Object.fromEntries(teams.map((t, i) => [t.org, (i % 2 ? [w, l] : [l, w]) as [number, number]])),
  });

  it("banks wins and projects only the games left", () => {
    const s = standings(teams, progress(50, 31));
    expect(s.reduce((a, t) => a + t.wins, 0)).toBeCloseTo((GAMES / 2) * 30, 6);
    const full = standings(teams);
    expect(s[1].wins).toBeCloseTo(50 + full[1].wins / 2, 6);
  });

  it("is certain once every game is played", () => {
    const recs = progress(0, 0);
    teams.forEach((t, i) => (recs.records[t.org] = [60 + i, 102 - i]));
    const s = standings(teams, { ...recs, remaining: 0 });
    expect(s.map((t) => t.wins)).toEqual(teams.map((_, i) => 60 + i));
    expect(new Set(s.map((t) => t.p_division))).toEqual(new Set([0, 1]));
  });
});
