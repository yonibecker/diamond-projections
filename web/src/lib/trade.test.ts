import { describe, expect, it } from "vitest";
import { assetTotals, cashAsset, pickAsset, seasonCost, winProbability } from "./trade";
import type { DraftPickValue, PlayerDetail } from "./types";

const q = (lo: number, hi: number) => Array.from({ length: 50 }, (_, i) => lo + ((hi - lo) * i) / 49);
const player = (id: string, lo: number, hi: number, cost = 0): PlayerDetail =>
  ({
    id,
    dist: { roc: q(lo, hi), war3: q(lo, hi), surplus_m: q(lo, hi) },
    surplus: {
      by_season: [
        { season: 2027, status: "arb", decision: "controlled", war: 1, value_m: 8, cost_m: cost, surplus_m: 8 - cost, cbt_m: cost },
        { season: 2028, status: "arb", decision: "non-tendered", war: 0, value_m: 0, cost_m: 9, surplus_m: -9 },
      ],
    },
  }) as unknown as PlayerDetail;

describe("winProbability", () => {
  it("is ~1 when every draw favors team 1 and ~0.5 for mirror images", () => {
    expect(winProbability([player("a", 10, 20)], [player("b", 0, 5)], "surplus_m")).toBe(1);
    const p = winProbability([player("a", 0, 10)], [player("b", 0, 10)], "surplus_m")!;
    expect(p).toBeGreaterThan(0.45);
    expect(p).toBeLessThan(0.55);
  });

  it("is null without distributions", () => {
    expect(winProbability([{ id: "x" } as unknown as PlayerDetail], [], "roc")).toBeNull();
  });
});

describe("seasonCost", () => {
  it("counts paid seasons and skips non-tenders", () => {
    expect(seasonCost([player("a", 0, 1, 4), player("b", 0, 1, 6)], 2027)).toEqual({ cost: 10, cbt: 10 });
    expect(seasonCost([player("a", 0, 1, 4)], 2028)).toEqual({ cost: 0, cbt: 0 });
  });
});

describe("picks and cash", () => {
  const band = (mean: number) => ({ p10: 0, p50: mean, p90: 2 * mean, mean });
  const pick = (n: number, mean: number): DraftPickValue => ({
    pick: n,
    n: 40,
    bonus_m: 2,
    p_mlb: 0.62,
    surplus_m: band(mean),
    roc_war: band(mean / 8),
    war_3yr: band(0.1),
    dist: { roc: q(0, mean / 4), war3: q(0, 0.2), surplus_m: q(-2, 2 * mean + 2) },
  });

  it("describes a pick and adds it to the totals", () => {
    const a = pickAsset(pick(35, 12));
    expect(a.key).toBe("pick:35");
    expect(a.name).toBe("Pick #35");
    expect(a.sub).toContain("62% reach MLB");
    expect(assetTotals([a, cashAsset(5)])).toEqual({ roc: 1.5, war3: 0.1, surplus: 17 });
  });

  it("values cash at face value with no WAR", () => {
    const c = cashAsset(5);
    expect(c.surplus_m).toEqual({ p10: 5, p50: 5, p90: 5, mean: 5 });
    expect(c.war_3yr.mean).toBe(0);
    expect(winProbability([cashAsset(5)], [cashAsset(3)], "surplus_m")).toBe(1);
    expect(winProbability([cashAsset(3)], [cashAsset(3)], "surplus_m")).toBe(0.5);
  });
});
