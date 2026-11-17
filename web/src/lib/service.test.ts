import { describe, expect, it } from "vitest";
import { fmtService, servicePlan, thresholds } from "./service";

describe("servicePlan", () => {
  it("opening-day call-up: six seasons of control, no Super Two", () => {
    const p = servicePlan(2027, 0);
    expect(p.fa_season).toBe(2033);
    expect(p.super_two).toBe(false);
    expect(p.seasons.filter((s) => s.status === "arb").map((s) => s.season)).toEqual([2030, 2031, 2032]);
  });

  it("a few weeks later buys a seventh season", () => {
    const { fullYearBy } = thresholds();
    expect(servicePlan(2027, fullYearBy).fa_season).toBe(2033);
    expect(servicePlan(2027, fullYearBy + 1).fa_season).toBe(2034);
  });

  it("an April-May call-up is Super Two: four arb years", () => {
    const p = servicePlan(2027, 30); // 156 days in 2027 -> 2.156 after 2029
    expect(p.super_two).toBe(true);
    expect(p.seasons.filter((s) => s.status === "arb").map((s) => s.season)).toEqual([2030, 2031, 2032, 2033]);
    expect(p.fa_season).toBe(2034);
  });

  it("a June call-up is neither", () => {
    const p = servicePlan(2027, 90);
    expect(p.super_two).toBe(false);
    expect(p.fa_season).toBe(2034);
  });

  it("formats service as years.days", () => {
    expect(fmtService(2 + 130 / 172)).toBe("2.130");
  });
});
