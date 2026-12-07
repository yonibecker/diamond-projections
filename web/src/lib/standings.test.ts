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
