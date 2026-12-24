"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "@/lib/api";
import { useFilters, useResource, useTeam, useTeams } from "@/lib/hooks";
import type { Position, RankingRow, TeamsResponse } from "@/lib/types";
import { CONTRACT_LABEL } from "@/lib/labels";
import { fmtMoney, fmtWar } from "@/lib/format";
import { type Asset, MAX_PLAYERS, OVERPAY_FLAT_M, OVERPAY_SHARE, bestPackage } from "@/lib/finder";
import { Avatar } from "./bits";
import { TopBar } from "./TopBar";
import { KeyboardBar } from "./KeyboardBar";

const POSITIONS: Position[] = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "SP", "RP"];
const TARGETS = 12;
const CHIPS = 24;
const PARTNER_NEEDS = 3;

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  if (!s.length) return 0;
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Positions where each club's next-season WAR trails the league median, biggest gap first. */
function gaps(league: TeamsResponse): Map<string, Position[]> {
  const med = new Map(POSITIONS.map((p) => [p, median(league.items.map((t) => t.war_next_by_pos[p] ?? 0))]));
  return new Map(
    league.items.map((t) => [
      t.org,
      POSITIONS.map((p) => ({ p, g: (t.war_next_by_pos[p] ?? 0) - med.get(p)! }))
        .filter((x) => x.g < 0)
        .sort((a, b) => a.g - b.g)
        .map((x) => x.p),
    ]),
  );
}

function setParams(patch: Record<string, string>) {
  const sp = new URLSearchParams(window.location.search);
  for (const [k, v] of Object.entries(patch)) sp.set(k, v);
  window.history.replaceState(null, "", `${window.location.pathname}?${sp.toString()}`);
}

/** Trade finder: for a club's need, the best targets elsewhere and a fair package from the club for each. */
export function TradeFinderView() {
  const [org, setOrg] = useState<string | null>(null);
  const [pos, setPos] = useState<Position | null>(null);
  const [maxPlayers, setMaxPlayers] = useState(MAX_PLAYERS);
  const [keep, setKeep] = useState<Set<string>>(new Set());
  useEffect(() => {
    const sp = new URLSearchParams(window.location.search);
    setOrg(sp.get("team")?.toUpperCase() ?? null);
    const p = sp.get("pos")?.toUpperCase() as Position | undefined;
    if (p && POSITIONS.includes(p)) setPos(p);
  }, []);

  const { data: options } = useFilters();
  const teams = useMemo(() => (options?.orgs ?? []).filter((o) => o.value !== "FA"), [options]);
  const { data: league } = useTeams();
  const { data: team, error: teamErr } = useTeam(org);
  const needs = useMemo(() => (league ? gaps(league) : new Map<string, Position[]>()), [league]);
  const myNeeds = org ? (needs.get(org) ?? []) : [];
  // A partner "needs" a position if it's one of its three biggest gaps.
  const partnerNeeds = useCallback(
    (o: string) => new Set<string>((needs.get(o) ?? []).slice(0, PARTNER_NEEDS)),
    [needs],
  );
  const need = pos ?? myNeeds[0] ?? null;

  const cands = useResource(need && `finder:${need}`, () =>
    api.rankings({ position: [need!], contract: ["pre_arb", "arb", "guaranteed"], sort: "war_3yr", limit: 80 }),
  );

  // The club's tradeable assets: roster players and top prospects with positive surplus.
  const assets = useMemo<(Asset & { row: RankingRow })[]>(() => {
    if (!team) return [];
    const seen = new Set<string>();
    const out: (Asset & { row: RankingRow })[] = [];
    for (const [rows, roster] of [
      [team.roster, true],
      [team.prospects, false],
    ] as const) {
      for (const r of rows) {
        if (seen.has(r.id)) continue;
        seen.add(r.id);
        out.push({ id: r.id, position: r.position, surplus: r.surplus_m.mean, war3: r.war_3yr.mean, roster: roster && r.status !== "prospect", row: r });
      }
    }
    return out.filter((a) => a.surplus > 0).sort((a, b) => b.surplus - a.surplus);
  }, [team]);

  const myBest = useMemo(
    () => Math.max(0, ...(team?.roster ?? []).filter((r) => r.position === need).map((r) => r.war_3yr.mean)),
    [team, need],
  );

  const results = useMemo(() => {
    if (!org || !need || !cands.data) return [];
    // Don't offer a roster player at the position being filled, or anyone marked "keep".
    const pool = assets.filter((a) => !keep.has(a.id) && !(a.roster && a.position === need));
    return cands.data.items
      .filter((t) => t.org && t.org !== org && t.war_3yr.mean > myBest)
      .slice(0, TARGETS)
      .map((t) => ({
        t,
        // A target paid more than he's worth costs no talent: the other club saves money.
        pkg:
          t.surplus_m.mean <= 0
            ? { ids: [], surplus: 0, war3: 0, fits: 0, score: 0 }
            : bestPackage(t.surplus_m.mean, pool, partnerNeeds(t.org!), maxPlayers),
      }));
  }, [org, need, cands.data, assets, keep, myBest, partnerNeeds, maxPlayers]);
  const byId = useMemo(() => new Map(assets.map((a) => [a.id, a])), [assets]);

  return (
    <>
      <TopBar />
      <div className="filters">
        <span className="filter-label">Trade finder</span>
        <div className="sort-group" style={{ marginLeft: 0 }}>
          <Link href="/trade" className="sort-btn">
            Builder
          </Link>
          <span className="sort-btn active" aria-current="page">
            Finder
          </span>
        </div>
        <label>
          <span className="sr-only">Your club</span>
          <select
            className="team-select"
            value={org ?? ""}
            onChange={(e) => {
              setOrg(e.target.value || null);
              setPos(null);
              setKeep(new Set());
              setParams({ team: e.target.value, pos: "" });
            }}
          >
            <option value="">Pick your club…</option>
            {teams.map((t) => (
              <option key={t.value} value={t.value}>
                {t.label}
              </option>
            ))}
          </select>
        </label>
        <label>
          <span className="sr-only">Position to fill</span>
          <select
            className="team-select"
            value={need ?? ""}
            disabled={!org}
            onChange={(e) => {
              setPos(e.target.value as Position);
              setParams({ pos: e.target.value });
            }}
          >
            {POSITIONS.map((p) => (
              <option key={p} value={p}>
                {p}
                {myNeeds.includes(p) ? ` · need #${myNeeds.indexOf(p) + 1}` : ""}
              </option>
            ))}
          </select>
        </label>
        <label>
          <span className="sr-only">Most players to give</span>
          <select
            className="team-select"
            value={maxPlayers}
            onChange={(e) => setMaxPlayers(Number(e.target.value))}
          >
            {[1, 2, 3].map((n) => (
              <option key={n} value={n}>
                Up to {n} player{n > 1 ? "s" : ""}
              </option>
            ))}
          </select>
        </label>
        <span className="filter-note">
          Packages pay at least the target&rsquo;s surplus, at most {Math.round(OVERPAY_SHARE * 100)}% + $
          {OVERPAY_FLAT_M}M over.
        </span>
      </div>
      <div className="main" id="content" role="main">
        <h1 className="sr-only">Trade finder</h1>
        <div style={{ minWidth: 0 }} className="grid-wrap">
          {!org && <p className="dim">Pick your club to see targets for its biggest need and a fair package for each.</p>}
          {teamErr && <div className="error-box">Couldn’t load the club: {teamErr.message}</div>}
          {cands.error && <div className="error-box">Couldn’t load targets: {cands.error.message}</div>}
          {org && need && !cands.data && !cands.error && <p className="dim">Loading…</p>}
          {org && need && cands.data && (
            <>
              <p className="ext-verdict" style={{ marginTop: 0 }}>
                {need} targets who beat {org}&rsquo;s best {need} ({fmtWar(myBest)} WAR over 3 years), with the
                package that pays for each.
              </p>
              <table className="grid compact finder">
                <thead>
                  <tr>
                    <th scope="col">Target</th>
                    <th scope="col" className="num" title="Mean fWAR, next 3 seasons">
                      3-yr
                    </th>
                    <th scope="col" className="num" title="Mean surplus value over his controlled seasons">
                      Surplus
                    </th>
                    <th scope="col">{org} sends</th>
                    <th scope="col" className="num" title="Change in your 3-yr WAR: what you get minus what you send">
                      Your 3-yr Δ
                    </th>
                    <th scope="col">
                      <span className="sr-only">Open</span>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {results.map(({ t, pkg }) => (
                    <tr key={t.id}>
                      <td>
                        <span className="player-link">
                          <Avatar src={t.headshot_url} name={t.name} className="avatar sm" />
                          <span>
                            {t.name}
                            <span className="sub">
                              {t.position} · {t.org} · {fmtWar(t.age)} · {CONTRACT_LABEL[t.contract_status]}
                            </span>
                          </span>
                        </span>
                      </td>
                      <td className="num strong">{fmtWar(t.war_3yr.mean)}</td>
                      <td className={`num ${t.surplus_m.mean >= 0 ? "surplus-pos" : "surplus-neg"}`}>
                        {fmtMoney(t.surplus_m.mean)}
                      </td>
                      <td>
                        {!pkg ? (
                          <span className="mute">No package within the limits</span>
                        ) : !pkg.ids.length ? (
                          <span className="dim">
                            Nothing of value: he costs {fmtMoney(-t.surplus_m.mean).replace("+", "")} more than he&rsquo;s
                            projected to be worth, so {t.org} saves money
                          </span>
                        ) : (
                          <ul className="pkg">
                            {pkg.ids.map((id) => {
                              const a = byId.get(id)!;
                              return (
                                <li key={id}>
                                  {a.row.name}{" "}
                                  <span className="dim">
                                    {a.position}
                                    {a.roster ? "" : " · prospect"} · {fmtMoney(a.surplus)}
                                  </span>
                                  {partnerNeeds(t.org!).has(a.position) && (
                                    <span className="tag" title={`${a.position} is one of ${t.org}’s three biggest gaps against the league median`}>
                                      fills their need
                                    </span>
                                  )}
                                </li>
                              );
                            })}
                          </ul>
                        )}
                      </td>
                      <td className="num">
                        {pkg ? (
                          <span className={t.war_3yr.mean - pkg.war3 >= 0 ? "surplus-pos" : "surplus-neg"}>
                            {t.war_3yr.mean - pkg.war3 >= 0 ? "+" : "−"}
                            {fmtWar(Math.abs(t.war_3yr.mean - pkg.war3))}
                          </span>
                        ) : (
                          "—"
                        )}
                      </td>
                      <td>
                        {pkg && (
                          <Link
                            className="btn"
                            href={`/trade?t1=${org}&t2=${t.org}&a=${pkg.ids.join(",")}&b=${t.id}`.replace("&a=&", "&")}
                          >
                            Open in Trade
                          </Link>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {!results.length && <p className="dim">No controlled {need} elsewhere projects better than yours.</p>}
              <p className="note">
                Targets: players on pre-arb, arb or guaranteed deals at {need} on other clubs whose next-3-year WAR beats
                your best at the position, best first. Each package is the cheapest fair one from your roster and top
                prospects: fewest players, prospects before major leaguers, and players at one of the other club&rsquo;s three
                biggest gaps against the league median. Surplus is club-agnostic ($8M per WAR over controlled seasons), so open a
                package in Trade to see both clubs&rsquo; odds and payroll.
              </p>
            </>
          )}
        </div>
        <aside className="detail trade-summary" aria-label="Your trade chips">
          {!team ? (
            <div className="empty">Your club&rsquo;s most valuable players and prospects show here.</div>
          ) : (
            <>
              <div className="d-head" style={{ display: "block" }}>
                <h2>{team.summary.name}</h2>
                <div className="d-sub">
                  Needs:{" "}
                  {myNeeds.length ? myNeeds.slice(0, 4).join(", ") : "none below the league median"}
                </div>
              </div>
              <div className="section-title">
                Trade chips <span className="aside">mark players you won&rsquo;t move</span>
              </div>
              <table className="history">
                <thead>
                  <tr>
                    <th scope="col">Player</th>
                    <th scope="col" className="num">
                      Surplus
                    </th>
                    <th scope="col">
                      <span className="sr-only">Keep</span>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {assets.slice(0, CHIPS).map((a) => {
                    const kept = keep.has(a.id);
                    return (
                      <tr key={a.id} className={kept ? "dim" : undefined}>
                        <td>
                          {a.row.name}
                          <span className="sub">
                            {a.position} · {a.roster ? "roster" : "prospect"}
                          </span>
                        </td>
                        <td className="num">{fmtMoney(a.surplus)}</td>
                        <td>
                          <button
                            type="button"
                            className={`btn${kept ? " primary" : ""}`}
                            aria-pressed={kept}
                            onClick={() =>
                              setKeep((s) => {
                                const n = new Set(s);
                                if (n.has(a.id)) n.delete(a.id);
                                else n.add(a.id);
                                return n;
                              })
                            }
                          >
                            {kept ? "Kept" : "Keep"}
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </>
          )}
        </aside>
      </div>
      <KeyboardBar showKeys={false} />
    </>
  );
}
