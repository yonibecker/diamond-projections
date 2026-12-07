import { describe, expect, it } from "vitest";
import { bestPackage, type Asset } from "./finder";

const a = (id: string, surplus: number, position = "SS", roster = false, war3 = 0): Asset => ({
  id,
  position,
  surplus,
  war3,
  roster,
});

describe("bestPackage", () => {
  it("pays at least the target's surplus without overpaying past the cap", () => {
    const p = bestPackage(20, [a("x", 50), a("y", 12), a("z", 9), a("w", 2)], new Set());
    expect(p).not.toBeNull();
    expect(p!.surplus).toBeGreaterThanOrEqual(20);
    expect(p!.surplus).toBeLessThanOrEqual(20 * 1.25 + 3);
    expect(p!.ids.sort()).toEqual(["y", "z"]);
  });

  it("prefers fewer players, prospects over roster players, and the partner's needs", () => {
    expect(bestPackage(10, [a("one", 11), a("p", 5), a("q", 5.5)], new Set())!.ids).toEqual(["one"]);
    const roster = bestPackage(10, [a("mlb", 10.5, "SS", true, 6), a("pro", 11)], new Set())!;
    expect(roster.ids).toEqual(["pro"]);
    const fit = bestPackage(10, [a("c", 10.5, "C"), a("rp", 10.2, "RP")], new Set(["C"]))!;
    expect(fit.ids).toEqual(["c"]);
  });

  it("returns null when nothing qualifies and respects the player limit", () => {
    expect(bestPackage(100, [a("x", 10), a("y", 10)], new Set())).toBeNull();
    expect(bestPackage(20, [a("x", 10), a("y", 11)], new Set(), 1)).toBeNull();
  });
});
