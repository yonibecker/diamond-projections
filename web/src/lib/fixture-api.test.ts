import players from "../../fixtures/players.json";
import trajectories from "../../fixtures/trajectories.json";
import comps from "../../fixtures/comps.json";
import meta from "../../fixtures/meta.json";
import draftPicks from "../../fixtures/draft_picks.json";
import market from "../../fixtures/market.json";
import * as fx from "./fixture-api";
import type { Band } from "./types";

const data = { players, trajectories, comps, meta, draftPicks, market } as unknown as fx.FixtureData;

const ordered = (b: Band) => b.p10 <= b.p50 && b.p50 <= b.p90;

describe("fixture data honours the contract invariants", () => {
  it("is marked as fixture data", () => {
    expect(data.meta.is_fixture).toBe(true);
    expect(data.players.length).toBeGreaterThanOrEqual(150);
  });
  it("has ordered bands everywhere", () => {
    for (const p of data.players) {
      expect(ordered(p.roc_war) && ordered(p.war_3yr) && ordered(p.surplus_m)).toBe(true);
      for (const s of data.trajectories[p.id].projected) expect(ordered(s)).toBe(true);
    }
  });
  it("covers prospects, MLB and vets", () => {
    const statuses = new Set(data.players.map((p) => p.status));
    expect([...statuses].sort()).toEqual(["mlb", "prospect", "vet"]);
  });
  it("ranks are a permutation per metric", () => {
    for (const k of ["roc_war", "war_3yr", "surplus"] as const) {
      const r = data.players.map((p) => p.ranks[k]).sort((a, b) => a - b);
      expect(r).toEqual(Array.from({ length: r.length }, (_, i) => i + 1));
    }
  });
  it("comps are sorted by similarity", () => {
    for (const c of Object.values(data.comps)) {
      const s = c.comps.map((x) => x.similarity);
      expect([...s].sort((a, b) => b - a)).toEqual(s);
    }
  });
});

describe("GET /rankings semantics", () => {
  it("sorts by mean desc by default and paginates", () => {
    const page1 = fx.rankings(data, { limit: 10 });
    expect(page1.total).toBe(data.players.length);
    expect(page1.items).toHaveLength(10);
    const vals = page1.items.map((r) => r.roc_war.mean);
    expect([...vals].sort((a, b) => b - a)).toEqual(vals);
    const page2 = fx.rankings(data, { limit: 10, offset: 10 });
    expect(page2.items[0].roc_war.mean).toBeLessThanOrEqual(vals[9]);
    expect(fx.rankings(data, { offset: 10_000 }).items).toEqual([]);
  });

  it("sorts ascending by surplus", () => {
    const r = fx.rankings(data, { sort: "surplus", order: "asc", limit: 1000 });
    const v = r.items.map((x) => x.surplus_m.mean);
    expect([...v].sort((a, b) => a - b)).toEqual(v);
  });

  it("filters AND across params, OR within a list", () => {
    const r = fx.rankings(data, { position: ["SS", "CF"], status: ["prospect"], limit: 1000 });
    expect(r.items.every((x) => ["SS", "CF"].includes(x.position) && x.status === "prospect")).toBe(true);
    expect(r.total).toBe(r.items.length);
  });

  it("FA matches null org; age/service bounds are inclusive", () => {
    const fa = fx.rankings(data, { org: ["FA"], limit: 1000 });
    expect(fa.items.every((x) => x.org === null)).toBe(true);
    const a = data.players[0].age;
    const r = fx.rankings(data, { age_min: a, age_max: a, limit: 1000 });
    expect(r.items.some((x) => x.id === data.players[0].id)).toBe(true);
    const svc = fx.rankings(data, { service_min: 6, limit: 1000 });
    expect(svc.items.every((x) => x.service_time.decimal >= 6)).toBe(true);
  });

  it("search is accent- and case-insensitive", () => {
    const withAccent = data.players.find((p) => /[áéíóúñ]/i.test(p.name))!;
    const plain = withAccent.name.normalize("NFD").replace(/[̀-ͯ]/g, "").toUpperCase();
    expect(fx.rankings(data, { q: plain }).items.map((x) => x.id)).toContain(withAccent.id);
  });

  it("filtering never renumbers ranks", () => {
    const all = fx.rankings(data, { limit: 1000 }).items;
    const some = fx.rankings(data, { status: ["vet"], limit: 1000 }).items;
    for (const r of some) expect(r.ranks).toEqual(all.find((x) => x.id === r.id)!.ranks);
  });

  it("rejects bad params with 422-style errors", () => {
    expect(() => fx.rankings(data, { limit: 0 })).toThrow(fx.InvalidParamError);
    expect(() => fx.rankings(data, { limit: 1001 })).toThrow(fx.InvalidParamError);
    expect(() => fx.rankings(data, { age_min: 30, age_max: 20 })).toThrow(fx.InvalidParamError);
  });
});

describe("player endpoints", () => {
  it("404s unknown ids", () => {
    expect(() => fx.player(data, "nope")).toThrow(fx.NotFoundError);
    expect(() => fx.trajectory(data, "nope")).toThrow(fx.NotFoundError);
    expect(() => fx.comps(data, "nope")).toThrow(fx.NotFoundError);
  });
  it("comps honours limit", () => {
    const id = data.players[0].id;
    expect(fx.comps(data, id, 3).comps).toHaveLength(3);
    expect(() => fx.comps(data, id, 31)).toThrow(fx.InvalidParamError);
  });
  it("filters lists FA last and counts match the population", () => {
    const f = fx.filters(data);
    expect(f.orgs.at(-1)?.value).toBe("FA");
    expect(f.statuses.reduce((s, o) => s + o.count, 0)).toBe(data.players.length);
  });
  it("inflate produces unique ids and consistent ranks", () => {
    const big = fx.inflate(data, 1200);
    expect(big.players).toHaveLength(1200);
    expect(new Set(big.players.map((p) => p.id)).size).toBe(1200);
    const r = big.players.map((p) => p.ranks.roc_war).sort((a, b) => a - b);
    expect(r[0]).toBe(1);
    expect(r.at(-1)).toBe(1200);
  });
});

describe("GET /decisions semantics", () => {
  it("lists an option that has no salary, like the API", () => {
    const p = data.players.find((x) => x.org && x.contract)!;
    const yr = fx.decisions(data).next_season! + 1;
    const one = { ...data, players: [{ ...p, contract: { ...p.contract!, options: [`${yr} club option`] } }] };
    const row = fx.decisions(one).items.find((r) => r.kind === "club_option");
    expect(row?.salary_m).toBeNull();
  });
});
