import { describe, expect, it } from "vitest";
import { extensionGain, extensionTable } from "./extension";
import type { SeasonValue } from "./types";

const sv = (season: number, decision: string, war: number, cost: number): SeasonValue => ({
  season, status: "arb", decision, war, value_m: war * 8, cost_m: cost, surplus_m: war * 8 - cost,
});

describe("extensionTable", () => {
  it("breaks even where the extension matches the status-quo surplus", () => {
    // Two controlled years at $5M, then free agency.
    const t = extensionTable([3, 3, 3], [sv(2027, "controlled", 3, 5), sv(2028, "controlled", 3, 5)], 2027, 8, 3);
    expect(t[1].status_quo_surplus_m).toBeCloseTo(38);
    expect(t[1].break_even_aav_m).toBeCloseTo(5); // controlled years: break-even = the arb salary
    expect(t[2].break_even_aav_m).toBeCloseTo((72 - 38) / 3); // = (5 + 5 + 24) / 3: FA year at market
    expect(t[2].fa_years).toBe(1);
    expect(t[2].status_quo_cost_m).toBeCloseTo(10);
    expect(extensionGain(t[2], t[2].break_even_aav_m)).toBeCloseTo(0);
  });

  it("treats a non-tender as the end of control", () => {
    const t = extensionTable([1, 1], [sv(2027, "non-tendered", 1, 9)], 2027, 8, 2);
    expect(t[0].status_quo_surplus_m).toBe(0);
    expect(t[0].fa_years).toBe(1);
    expect(t[0].break_even_aav_m).toBeCloseTo(8);
  });
});
