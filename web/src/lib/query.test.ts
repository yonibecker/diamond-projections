import { activeFilterCount, parseQuery, serializeQuery } from "./query";

describe("query <-> URL", () => {
  it("round-trips every filter", () => {
    const qs =
      "position=SS,CF&org=PIT,FA&status=prospect&contract=pre_arb,arb&player_type=hitter&age_min=18&age_max=25.5&service_min=0&service_max=3&q=pe%C3%B1a&sort=surplus&order=asc";
    const q = parseQuery(new URLSearchParams(qs));
    expect(q).toEqual({
      position: ["SS", "CF"],
      org: ["PIT", "FA"],
      status: ["prospect"],
      contract: ["pre_arb", "arb"],
      player_type: "hitter",
      age_min: 18,
      age_max: 25.5,
      service_min: 0,
      service_max: 3,
      q: "peña",
      sort: "surplus",
      order: "asc",
    });
    expect(parseQuery(serializeQuery(q))).toEqual(q);
  });

  it("drops invalid values instead of throwing", () => {
    const q = parseQuery(new URLSearchParams("position=SS,XX&status=bogus&sort=nope&age_min=abc&order=up"));
    expect(q).toEqual({ position: ["SS"] });
  });

  it("omits defaults unless asked", () => {
    expect(serializeQuery({ sort: "roc_war", order: "desc" }).toString()).toBe("");
    expect(serializeQuery({ sort: "roc_war", order: "desc" }, { keepDefaults: true }).toString()).toBe(
      "sort=roc_war&order=desc",
    );
  });

  it("counts active filters, not sort", () => {
    expect(activeFilterCount({ sort: "surplus", age_min: 20, age_max: 24, position: ["C"] })).toBe(2);
  });
});
