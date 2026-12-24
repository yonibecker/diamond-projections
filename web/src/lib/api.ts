/**
 * Data layer. If NEXT_PUBLIC_API_URL is set, every call goes to the real
 * API (Phase 4 FastAPI). Otherwise the bundled fixtures are served by the
 * in-process fixture backend, which is lazy-loaded so it stays out of the
 * main bundle when a real API is configured.
 */
import type {
  ApiError,
  AvailableResponse,
  DecisionsResponse,
  DraftPicksResponse,
  CompsResponse,
  FiltersResponse,
  FreeAgentsResponse,
  HistoryResponse,
  MetaResponse,
  PlayerDetail,
  PlayerStatsResponse,
  RankingsQuery,
  RankingsResponse,
  SignalsResponse,
  TeamResponse,
  TeamsResponse,
  TrajectoryResponse,
} from "./types";
import { serializeQuery } from "./query";
import type { FixtureData } from "./fixture-api";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "").replace(/\/+$/, "");
export const USING_FIXTURES = API_URL === "";

export class ApiRequestError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
  ) {
    super(message);
  }
}

async function http<T>(path: string): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, { headers: { Accept: "application/json" } });
  if (!res.ok) {
    let body: ApiError | null = null;
    try {
      body = (await res.json()) as ApiError;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiRequestError(res.status, body?.error.code ?? "internal", body?.error.message ?? res.statusText);
  }
  return (await res.json()) as T;
}

let fixturePromise: Promise<{ api: typeof import("./fixture-api"); data: FixtureData }> | null = null;
function fixtures() {
  fixturePromise ??= (async () => {
    const [api, players, trajectories, comps, meta, draftPicks, market, stats] = await Promise.all([
      import("./fixture-api"),
      import("../../fixtures/players.json"),
      import("../../fixtures/trajectories.json"),
      import("../../fixtures/comps.json"),
      import("../../fixtures/meta.json"),
      import("../../fixtures/draft_picks.json"),
      import("../../fixtures/market.json"),
      import("../../fixtures/stats.json"),
    ]);
    const base = {
      players: players.default,
      trajectories: trajectories.default,
      comps: comps.default,
      meta: meta.default,
      draftPicks: draftPicks.default,
      market: market.default,
      stats: stats.default,
    } as unknown as FixtureData;
    const rows = Number(process.env.NEXT_PUBLIC_FIXTURE_ROWS ?? 0);
    return { api, data: api.inflate(base, rows) };
  })();
  return fixturePromise;
}

/** Run a fixture handler, mapping its errors onto ApiRequestError like the HTTP path. */
async function local<T>(fn: (f: Awaited<ReturnType<typeof fixtures>>) => T): Promise<T> {
  const f = await fixtures();
  try {
    return fn(f);
  } catch (e) {
    if (e instanceof f.api.NotFoundError) throw new ApiRequestError(404, "not_found", e.message);
    if (e instanceof f.api.InvalidParamError) throw new ApiRequestError(422, "invalid_param", e.message);
    throw e;
  }
}

const enc = encodeURIComponent;

export const api = {
  rankings(q: RankingsQuery): Promise<RankingsResponse> {
    if (USING_FIXTURES) return local(({ api, data }) => api.rankings(data, q));
    return http(`/rankings?${serializeQuery(q, { keepDefaults: true })}`);
  },
  player(id: string): Promise<PlayerDetail> {
    if (USING_FIXTURES) return local(({ api, data }) => api.player(data, id));
    return http(`/players/${enc(id)}`);
  },
  trajectory(id: string): Promise<TrajectoryResponse> {
    if (USING_FIXTURES) return local(({ api, data }) => api.trajectory(data, id));
    return http(`/players/${enc(id)}/trajectory`);
  },
  comps(id: string, limit = 10): Promise<CompsResponse> {
    if (USING_FIXTURES) return local(({ api, data }) => api.comps(data, id, limit));
    return http(`/players/${enc(id)}/comps?limit=${limit}`);
  },
  history(id: string): Promise<HistoryResponse> {
    if (USING_FIXTURES) return local(({ api, data }) => api.history(data, id));
    return http(`/players/${enc(id)}/history`);
  },
  playerStats(id: string): Promise<PlayerStatsResponse> {
    if (USING_FIXTURES) return local(({ api, data }) => api.playerStats(data, id));
    return http(`/players/${enc(id)}/stats`);
  },
  teams(): Promise<TeamsResponse> {
    if (USING_FIXTURES) return local(({ api, data }) => api.teams(data));
    return http(`/teams`);
  },
  team(org: string): Promise<TeamResponse> {
    if (USING_FIXTURES) return local(({ api, data }) => api.team(data, org));
    return http(`/teams/${enc(org)}`);
  },
  signals(): Promise<SignalsResponse> {
    if (USING_FIXTURES) return local(({ api, data }) => api.signals(data));
    return http(`/signals`);
  },
  draftPicks(): Promise<DraftPicksResponse> {
    if (USING_FIXTURES) return local(({ api, data }) => api.draftPicks(data));
    return http(`/draft-picks`);
  },
  decisions(): Promise<DecisionsResponse> {
    if (USING_FIXTURES) return local(({ api, data }) => api.decisions(data));
    return http(`/decisions`);
  },
  available(): Promise<AvailableResponse> {
    if (USING_FIXTURES) return local(({ api, data }) => api.available(data));
    return http(`/available`);
  },
  freeAgents(): Promise<FreeAgentsResponse> {
    if (USING_FIXTURES) return local(({ api, data }) => api.freeAgents(data));
    return http(`/free-agents`);
  },
  filters(): Promise<FiltersResponse> {
    if (USING_FIXTURES) return local(({ api, data }) => api.filters(data));
    return http(`/filters`);
  },
  meta(): Promise<MetaResponse> {
    if (USING_FIXTURES) return local(({ data }) => data.meta);
    return http(`/meta`);
  },
};
