import { fmtEra, fmtMoney, fmtRankDelta, fmtWar, fold, initials, niceStep } from "./format";

describe("format", () => {
  it("never prints -0.0", () => {
    expect(fmtWar(-0.04)).toBe("0.0");
    expect(fmtWar(3.25)).toBe("3.3");
  });
  it("formats signed money with a real minus", () => {
    expect(fmtMoney(12.4)).toBe("+$12M");
    expect(fmtMoney(-48.6)).toBe("−$49M");
    expect(fmtMoney(0.2)).toBe("$0M");
  });
  it("folds accents for search", () => {
    expect(fold("Núñez Peña")).toBe("nunez pena");
  });
  it("misc", () => {
    expect(initials("Julián Brandt #3")).toBe("JB");
    expect(fmtEra(2014, null)).toBe("'14–");
    expect(fmtEra(1999, 2008)).toBe("'99–'08");
    expect(fmtRankDelta(3)).toEqual({ text: "▲3", dir: "up" });
    expect(fmtRankDelta(null).dir).toBe("new");
    expect(niceStep(9, 4)).toBe(2);
    expect(niceStep(60, 4)).toBe(20);
  });
});
