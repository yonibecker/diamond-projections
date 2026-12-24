"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { PlayerDetail, RankingRow, RankingsQuery, TrajectoryResponse } from "./types";
import { serializeQuery } from "./query";

/* ---------------- tiny keyed cache ---------------- */

const cache = new Map<string, Promise<unknown>>();

export function cached<T>(key: string, fn: () => Promise<T>): Promise<T> {
  let p = cache.get(key) as Promise<T> | undefined;
  if (!p) {
    p = fn();
    cache.set(key, p);
    p.catch(() => cache.delete(key));
  }
  return p;
}

export interface Resource<T> {
  data: T | undefined;
  error: Error | undefined;
  loading: boolean;
}

/** Fetch-once-per-key resource. `key = null` skips. */
export function useResource<T>(key: string | null, fn: () => Promise<T>): Resource<T> {
  const [state, setState] = useState<{ key: string | null; data?: T; error?: Error }>({ key: null });
  const fnRef = useRef(fn);
  fnRef.current = fn;
  useEffect(() => {
    if (key == null) return;
    let live = true;
    cached(key, () => fnRef.current()).then(
      (data) => live && setState({ key, data }),
      (error: Error) => live && setState({ key, error }),
    );
    return () => {
      live = false;
    };
  }, [key]);
  const fresh = state.key === key;
  return {
    data: fresh ? state.data : undefined,
    error: fresh ? state.error : undefined,
    loading: key != null && (!fresh || (state.data === undefined && state.error === undefined)),
  };
}

export const usePlayer = (id: string | null) => useResource(id && `player:${id}`, () => api.player(id!));
export const useTrajectory = (id: string | null) => useResource(id && `traj:${id}`, () => api.trajectory(id!));
export const useComps = (id: string | null, limit = 10) =>
  useResource(id && `comps:${id}:${limit}`, () => api.comps(id!, limit));
export const useHistory = (id: string | null) => useResource(id && `hist:${id}`, () => api.history(id!));
export const usePlayerStats = (id: string | null) => useResource(id && `stats:${id}`, () => api.playerStats(id!));
export const useTeams = () => useResource("teams", () => api.teams());
export const useTeam = (org: string | null) => useResource(org && `team:${org}`, () => api.team(org!));
export const useSignals = () => useResource("signals", () => api.signals());
export const useAvailable = () => useResource("available", () => api.available());
export const useFreeAgents = () => useResource("free-agents", () => api.freeAgents());
export const useDecisions = () => useResource("decisions", () => api.decisions());
export const useDraftPicks = () => useResource("draft-picks", () => api.draftPicks());
export const useFilters = () => useResource("filters", () => api.filters());
export const useMeta = () => useResource("meta", () => api.meta());

/* ---------------- paged rankings ---------------- */

export const PAGE_SIZE = 200;

interface RankingsState {
  key: string;
  rows: RankingRow[];
  total: number | null;
  loadingMore: boolean;
  error?: Error;
}

/**
 * Accumulates /rankings pages for a query. `loadMore()` fetches the next page
 * if there is one; the table calls it as the user scrolls near the end.
 */
export function useRankings(query: RankingsQuery) {
  const key = serializeQuery({ ...query, limit: undefined, offset: undefined }, { keepDefaults: true }).toString();
  const [state, setState] = useState<RankingsState>({ key, rows: [], total: null, loadingMore: true });
  const inflight = useRef<string | null>(null);
  const queryRef = useRef(query);
  queryRef.current = query;

  const fetchPage = useCallback((k: string, offset: number) => {
    const tag = `${k}@${offset}`;
    if (inflight.current === tag) return;
    inflight.current = tag;
    api.rankings({ ...queryRef.current, limit: PAGE_SIZE, offset }).then(
      (res) => {
        inflight.current = null;
        setState((s) => {
          if (s.key !== k) return s;
          const rows = offset === 0 ? res.items : [...s.rows, ...res.items];
          return { key: k, rows, total: res.total, loadingMore: false };
        });
      },
      (error: Error) => {
        inflight.current = null;
        setState((s) => (s.key === k ? { ...s, loadingMore: false, error } : s));
      },
    );
  }, []);

  useEffect(() => {
    setState({ key, rows: [], total: null, loadingMore: true });
    fetchPage(key, 0);
  }, [key, fetchPage]);

  const fresh = state.key === key;
  // Keep the last loaded rows on screen while a new query loads (marked
  // `stale`), instead of blanking the table on every filter or sort change.
  const last = useRef<{ rows: RankingRow[]; total: number | null }>({ rows: [], total: null });
  if (fresh && state.rows.length) last.current = { rows: state.rows, total: state.total };
  const waiting = !fresh || (state.loadingMore && state.rows.length === 0 && !state.error);
  const stale = waiting && last.current.rows.length > 0;
  const rows = stale ? last.current.rows : fresh ? state.rows : [];
  const total = stale ? last.current.total : fresh ? state.total : null;

  const stateRef = useRef(state);
  stateRef.current = state;
  const loadMore = useCallback(() => {
    const s = stateRef.current;
    if (s.key !== key || s.loadingMore || s.total == null || s.rows.length >= s.total) return;
    setState({ ...s, loadingMore: true });
    fetchPage(key, s.rows.length);
  }, [key, fetchPage]);

  return {
    rows,
    total,
    loading: waiting && !stale,
    stale,
    error: fresh ? state.error : undefined,
    hasMore: total != null && rows.length < total,
    loadMore,
  };
}

/**
 * Several players by id, each fetched once (shared cache with usePlayer) and
 * kept while others load, so adding or removing one doesn't refetch or blank
 * the rest.
 */
export function usePlayers(ids: string[]) {
  const [got, setGot] = useState<Record<string, PlayerDetail>>({});
  const [error, setError] = useState<Error | undefined>();
  const key = ids.join(",");
  useEffect(() => {
    let live = true;
    for (const id of key ? key.split(",") : []) {
      cached(`player:${id}`, () => api.player(id)).then(
        (p) => live && setGot((g) => (g[id] ? g : { ...g, [id]: p })),
        (e: Error) => live && setError(e),
      );
    }
    return () => {
      live = false;
    };
  }, [key]);
  return { byId: got, loading: ids.some((id) => !got[id]), error };
}

/** Trajectories by id, each fetched once and kept while others load. */
export function useTrajectories(ids: string[]) {
  const [got, setGot] = useState<Record<string, TrajectoryResponse>>({});
  const key = ids.join(",");
  useEffect(() => {
    let live = true;
    for (const id of key ? key.split(",") : []) {
      cached(`traj:${id}`, () => api.trajectory(id)).then(
        (t) => live && setGot((g) => (g[id] ? g : { ...g, [id]: t })),
        () => undefined,
      );
    }
    return () => {
      live = false;
    };
  }, [key]);
  return got;
}
