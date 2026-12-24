/**
 * Golden outputs of the reference fixture backend (src/lib/fixture-api.ts)
 * for the Python API parity tests (tests/test_api_contract.py).
 *
 *   npx vite-node scripts/api-parity-golden.ts   # from web/
 *
 * Writes ../tests/fixtures/api_parity_golden.json. Rerun when the fixtures
 * or the reference semantics change.
 */
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import * as fx from "../src/lib/fixture-api";
import { parseQuery } from "../src/lib/query";
import players from "../fixtures/players.json";
import trajectories from "../fixtures/trajectories.json";
import comps from "../fixtures/comps.json";
import meta from "../fixtures/meta.json";
import draftPicks from "../fixtures/draft_picks.json";
import market from "../fixtures/market.json";
import stats from "../fixtures/stats.json";

const data = { players, trajectories, comps, meta, draftPicks, market, stats } as unknown as fx.FixtureData;

const CASES: Record<string, string>[] = [
  {},
  { limit: "1000" },
  { sort: "war_3yr", limit: "1000" },
  { sort: "surplus", limit: "1000" },
  { sort: "roc_war", order: "asc", limit: "1000" },
  { sort: "surplus", order: "asc", limit: "1000" },
  { limit: "25", offset: "50" },
  { offset: "149" },
  { offset: "500" },
  { position: "SS,CF" },
  { position: "DH" },
  { position: "SP", sort: "surplus" },
  { position: "TWP" },
  { player_type: "hitter", limit: "1000" },
  { player_type: "pitcher", limit: "1000" },
  { age_min: "22", age_max: "25.9" },
  { age_max: "21.9", sort: "war_3yr" },
  { age_min: "30" },
  { org: "FA" },
  { org: "PIT,NYY,FA" },
  { org: "pit" },
  { status: "prospect", sort: "surplus" },
  { status: "mlb,vet", order: "asc" },
  { service_min: "3", service_max: "5.999" },
  { service_min: "6" },
  { contract: "pre_arb,arb" },
  { contract: "free_agent" },
  { q: "pena" },
  { q: "PEÑA" },
  { q: "  jose " },
  { q: "  " },
  { q: "zzzz" },
  { position: "SS,2B", age_max: "25", status: "prospect", sort: "surplus" },
  { player_type: "pitcher", contract: "guaranteed", org: "LAD,NYY,NYM", order: "asc" },
];

const rankings = CASES.map((params) => {
  const r = fx.rankings(data, parseQuery(new URLSearchParams(params)));
  return {
    params,
    total: r.total,
    limit: r.limit,
    offset: r.offset,
    sort: r.sort,
    order: r.order,
    ids: r.items.map((i) => i.id),
  };
});

const out = {
  rankings,
  filters: fx.filters(data),
  comps_limit_3: Object.fromEntries(data.players.slice(0, 5).map((p) => [p.id, fx.comps(data, p.id, 3)])),
  teams: fx.teams(data),
  team: Object.fromEntries(fx.teams(data).items.map((t) => [t.org, fx.team(data, t.org)])),
  free_agents: fx.freeAgents(data),
  signals: fx.signals(data),
  decisions: fx.decisions(data),
  available: fx.available(data),
  player_stats: Object.fromEntries(data.players.slice(0, 5).map((p) => [p.id, fx.playerStats(data, p.id)])),
  history: Object.fromEntries(data.players.slice(0, 5).map((p) => [p.id, fx.history(data, p.id)])),
};
const dest = resolve(__dirname, "../../tests/fixtures/api_parity_golden.json");
writeFileSync(dest, JSON.stringify(out, null, 1) + "\n");
console.log(`wrote ${dest} (${rankings.length} ranking cases)`);
