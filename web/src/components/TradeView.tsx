"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "next/navigation";
import { api } from "@/lib/api";
import { useFilters, usePlayers, useTeams } from "@/lib/hooks";
import { seasonCost, winProbability } from "@/lib/trade";
import type { PlayerDetail, RankingRow } from "@/lib/types";
import { CONTRACT_LABEL } from "@/lib/labels";
import { fmtMoney, fmtWar } from "@/lib/format";
import { Avatar } from "./bits";
import { TopBar } from "./TopBar";
import { KeyboardBar } from "./KeyboardBar";

type Side = "a" | "b";
const SIDES: Side[] = ["a", "b"];
const TEAM_PARAM: Record<Side, string> = { a: "t1", b: "t2" };
const MAX_PER_SIDE = 12;

const ids = (v: string | null) => (v ?? "").split(",").filter(Boolean).slice(0, MAX_PER_SIDE);

interface TradeState {
  team: Record<Side, string | null>;
  /** Players each team sends (from its own organization). */
  sends: Record<Side, string[]>;
}

function writeUrl(next: TradeState) {
  const sp = new URLSearchParams(window.location.search);
  for (const s of SIDES) {
    const t = next.team[s];
    if (t) sp.set(TEAM_PARAM[s], t);
    else sp.delete(TEAM_PARAM[s]);
    if (next.sends[s].length) sp.set(s, next.sends[s].join(","));
    else sp.delete(s);
  }
  const qs = sp.toString().replace(/%2C/gi, ",");
  window.history.replaceState(null, "", `${window.location.pathname}${qs ? `?${qs}` : ""}`);
}

interface Totals {
  roc: number;
  war3: number;
  surplus: number;
  guaranteed: number;
}

function totals(ps: PlayerDetail[]): Totals {
  return ps.reduce(
    (t, p) => ({
      roc: t.roc + p.roc_war.mean,
      war3: t.war3 + p.war_3yr.mean,
      surplus: t.surplus + p.surplus_m.mean,
      guaranteed: t.guaranteed + (p.contract?.guaranteed_remaining_m ?? 0),
    }),
    { roc: 0, war3: 0, surplus: 0, guaranteed: 0 },
  );
}

function Search({ org, onAdd, exclude }: { org: string; onAdd: (r: RankingRow) => void; exclude: Set<string> }) {
  const [q, setQ] = useState("");
  const [focused, setFocused] = useState(false);
  const [hits, setHits] = useState<RankingRow[]>([]);
  useEffect(() => {
    const term = q.trim();
    if (!focused && !term) {
      setHits([]);
      return;
    }
    let live = true;
    const t = setTimeout(() => {
      // With no search text, list the club's most valuable players.
      const query = term.length >= 2 ? { q: term, org: [org], limit: 8 } : { org: [org], sort: "surplus" as const, limit: 8 };
      api.rankings(query).then(
        (r) => live && setHits(r.items),
        () => live && setHits([]),
      );
    }, 150);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [q, org, focused]);
  const shown = hits.filter((h) => !exclude.has(h.id));
  return (
    <div className="trade-search">
      <label className="search wide">
        <span className="sr-only">Add a player this team sends</span>
        <input
          type="search"
          placeholder="Search this organization…"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          onFocus={() => setFocused(true)}
          onBlur={() => setTimeout(() => setFocused(false), 150)}
          autoComplete="off"
          spellCheck={false}
          onKeyDown={(e) => {
            if (e.key === "Enter" && shown[0]) {
              onAdd(shown[0]);
              setQ("");
            }
            if (e.key === "Escape") (e.target as HTMLInputElement).blur();
          }}
        />
      </label>
      {(focused || q.trim()) && shown.length > 0 && (
        <ul className="trade-hits" role="listbox">
          {shown.map((h) => (
            <li key={h.id}>
              <button
                role="option"
                aria-selected={false}
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => {
                  onAdd(h);
                  setQ("");
                }}
              >
                <span>{h.name}</span>
                <span className="dim">
                  {h.position} · {h.level} · {fmtWar(h.age)}
                </span>
                <span className="mono">{fmtMoney(h.surplus_m.mean)}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function SideCard({
  side,
  team,
  teams,
  otherTeam,
  onTeam,
  players,
  loading,
  onAdd,
  onRemove,
  exclude,
}: {
  side: Side;
  team: string | null;
  teams: { value: string; label: string }[];
  otherTeam: string | null;
  onTeam: (org: string | null) => void;
  players: PlayerDetail[];
  loading: boolean;
  onAdd: (r: RankingRow) => void;
  onRemove: (id: string) => void;
  exclude: Set<string>;
}) {
  const t = totals(players);
  const name = teams.find((o) => o.value === team)?.label;
  return (
    <section className="trade-side">
      <label className="team-pick">
        <span className="section-title">Team {side === "a" ? 1 : 2}</span>
        <select value={team ?? ""} onChange={(e) => onTeam(e.target.value || null)}>
          <option value="">Select a team…</option>
          {teams.map((o) => (
            <option key={o.value} value={o.value} disabled={o.value === otherTeam}>
              {o.label}
            </option>
          ))}
        </select>
      </label>
      {team ? (
        <>
          <h2 className="section-title">
            {name} send{" "}
            <span className="aside">
              {players.length} player{players.length === 1 ? "" : "s"}
            </span>
          </h2>
          <Search org={team} onAdd={onAdd} exclude={exclude} />
        </>
      ) : (
        <p className="dim trade-empty">Pick a team, then add the players it sends.</p>
      )}
      {loading && !players.length && team && <p className="dim">Loading…</p>}
      {players.length > 0 && (
        <table className="grid trade">
          <thead>
            <tr>
              <th scope="col">Player</th>
              <th scope="col" title="Contract status · first free-agent season">Contract</th>
              <th scope="col" className="num" title="Mean fWAR, next 3 seasons">3-yr</th>
              <th scope="col" className="num" title="Mean rest-of-career fWAR (p10–p90)">RoC</th>
              <th scope="col" className="num" title="Mean surplus value, $M (p10–p90)">Surplus</th>
              <th scope="col"><span className="sr-only">Remove</span></th>
            </tr>
          </thead>
          <tbody>
            {players.map((p) => (
              <tr key={p.id}>
                <td>
                  <Link href={`/?player=${p.id}`} className="player-link">
                    <Avatar src={p.headshot_url} name={p.name} className="avatar sm" />
                    <span>
                      {p.name}
                      <span className="sub">
                        {p.position} · {p.level} · {fmtWar(p.age)}
                      </span>
                    </span>
                  </Link>
                </td>
                <td className="dim">
                  {CONTRACT_LABEL[p.contract_status]}
                  {p.contract?.fa_eligible_season ? <span className="sub">FA {p.contract.fa_eligible_season}</span> : null}
                </td>
                <td className="num">{fmtWar(p.war_3yr.mean)}</td>
                <td className="num">
                  {fmtWar(p.roc_war.mean)}
                  <span className="sub-range">
                    {fmtWar(p.roc_war.p10, 0)}–{fmtWar(p.roc_war.p90, 0)}
                  </span>
                </td>
                <td className={`num ${p.surplus_m.mean >= 0 ? "surplus-pos" : "surplus-neg"}`}>
                  {fmtMoney(p.surplus_m.mean)}
                  <span className="sub-range">
                    {fmtMoney(p.surplus_m.p10)} to {fmtMoney(p.surplus_m.p90)}
                  </span>
                </td>
                <td>
                  <button className="icon-btn" aria-label={`Remove ${p.name}`} onClick={() => onRemove(p.id)}>
                    ×
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr>
              <th scope="row">Total</th>
              <td className="dim">{t.guaranteed > 0 ? `$${Math.round(t.guaranteed)}M guaranteed` : ""}</td>
              <td className="num">{fmtWar(t.war3)}</td>
              <td className="num">{fmtWar(t.roc)}</td>
              <td className={`num ${t.surplus >= 0 ? "surplus-pos" : "surplus-neg"}`}>{fmtMoney(t.surplus)}</td>
              <td />
            </tr>
          </tfoot>
        </table>
      )}
    </section>
  );
}

/** Trade evaluator: pick two teams and the players each sends, valued with the rankings' projections. */
export function TradeView() {
  const sp = useSearchParams();
  const state = useMemo<TradeState>(
    () => ({
      team: { a: sp.get(TEAM_PARAM.a)?.toUpperCase() || null, b: sp.get(TEAM_PARAM.b)?.toUpperCase() || null },
      sends: { a: ids(sp.get("a")), b: ids(sp.get("b")) },
    }),
    [sp],
  );
  const { data: options } = useFilters();
  const teams = useMemo(() => (options?.orgs ?? []).filter((o) => o.value !== "FA"), [options]);
  const teamName = (s: Side) => teams.find((o) => o.value === state.team[s])?.label ?? state.team[s] ?? "";

  const all = [...state.sends.a, ...state.sends.b];
  const { byId, loading, error } = usePlayers(all);
  const players = (s: Side) => state.sends[s].map((id) => byId[id]).filter((p): p is PlayerDetail => !!p);
  const exclude = new Set(all);

  const update = (patch: Partial<TradeState>) => writeUrl({ ...state, ...patch });
  const setTeam = (s: Side, org: string | null) =>
    update({ team: { ...state.team, [s]: org }, sends: { ...state.sends, [s]: [] } });

  // Team 1 receives what team 2 sends, and vice versa.
  const sendA = totals(players("a"));
  const sendB = totals(players("b"));
  const net = { surplus: sendB.surplus - sendA.surplus, war3: sendB.war3 - sendA.war3, roc: sendB.roc - sendA.roc };
  const ready = !!state.team.a && !!state.team.b && state.sends.a.length > 0 && state.sends.b.length > 0 && !loading;
  const winner = (x: number) => teamName(x >= 0 ? "a" : "b");
  const { data: league } = useTeams();
  const pa = players("a");
  const pb = players("b");
  // Team 1 receives pb and sends pa.
  const odds = ready
    ? {
        surplus: winProbability(pb, pa, "surplus_m"),
        war3: winProbability(pb, pa, "war3"),
        roc: winProbability(pb, pa, "roc"),
      }
    : null;
  const seasons = league?.next_season ? [0, 1, 2].map((k) => league.next_season! + k) : [];
  const teamPayroll = (s: Side, season: number) =>
    league?.items.find((t) => t.org === state.team[s])?.payroll.find((x) => x.season === season)?.cbt_m;
  const lux = league?.cbt_thresholds_m[0];

  return (
    <>
      <TopBar />
      <main className="page">
        <header className="page-head">
          <h1>Trade evaluator</h1>
          <p className="lede">
            Pick two teams and the players each one sends. Each team receives what the other sends. Totals add each
            player&rsquo;s expected value (the mean of his simulated careers); the p10&ndash;p90 ranges are per player
            and are not summed. Surplus counts only seasons the acquiring club controls, at $8M per WAR.
          </p>
        </header>
        {error && <div className="error-box">Couldn’t load players: {error.message}</div>}
        {ready && (
          <div className="trade-verdict" aria-live="polite">
            {Math.abs(net.surplus) < 0.5 ? (
              <strong>Even on surplus value.</strong>
            ) : (
              <strong>
                {winner(net.surplus)} gain {fmtMoney(Math.abs(net.surplus)).replace(/^[+−]/, "")} in surplus value.
              </strong>
            )}
            <span className="dim">
              Next 3 years: {winner(net.war3)} +{fmtWar(Math.abs(net.war3))} WAR · Rest of career: {winner(net.roc)} +
              {fmtWar(Math.abs(net.roc))} WAR
            </span>
          </div>
        )}
        {ready && odds && (
          <div className="trade-extra">
            <section>
              <h2 className="section-title">
                Chance {teamName("a")} come out ahead <span className="aside">independent draws per player</span>
              </h2>
              <dl className="d-facts ext-facts">
                {(
                  [
                    ["Surplus value", odds.surplus],
                    ["Next 3 years WAR", odds.war3],
                    ["Rest-of-career WAR", odds.roc],
                  ] as const
                ).map(([label, v]) => (
                  <div key={label} style={{ display: "contents" }}>
                    <dt>{label}</dt>
                    <dd>
                      {v == null ? (
                        "—"
                      ) : (
                        <>
                          <span className="strong">{Math.round(v * 100)}%</span>
                          <span className="dim"> · {teamName("b")} {Math.round((1 - v) * 100)}%</span>
                        </>
                      )}
                    </dd>
                  </div>
                ))}
              </dl>
              <p className="note">
                Each player&rsquo;s outcome is drawn from his own projected range, independently of the others, 4,000
                times.
              </p>
            </section>
            {seasons.length > 0 && (
              <section>
                <h2 className="section-title">
                  Payroll effect <span className="aside">expected salary change, $M · luxury-tax payroll after</span>
                </h2>
                <table className="grid">
                  <thead>
                    <tr>
                      <th scope="col">Season</th>
                      {SIDES.map((s) => (
                        <th key={s} scope="col" className="num">{state.team[s]}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {seasons.map((season) => (
                      <tr key={season}>
                        <td className="strong">{season}</td>
                        {SIDES.map((s) => {
                          const inn = seasonCost(s === "a" ? pb : pa, season);
                          const out = seasonCost(s === "a" ? pa : pb, season);
                          const d = inn.cost - out.cost;
                          const before = teamPayroll(s, season);
                          const after = before == null ? null : before + inn.cbt - out.cbt;
                          return (
                            <td key={s} className="num">
                              <span className={d > 0.05 ? "surplus-neg" : d < -0.05 ? "surplus-pos" : "dim"}>
                                {d > 0.05 ? "+" : d < -0.05 ? "−" : "±"}${fmtWar(Math.abs(d))}M
                              </span>
                              {after != null && (
                                <span className={`sub${lux != null && after > lux ? " surplus-neg" : ""}`}>
                                  tax payroll ${fmtWar(after, 0)}M{lux != null && after > lux ? " · over" : ""}
                                </span>
                              )}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
                {lux != null && (
                  <p className="note">First luxury-tax threshold: ${lux}M (2026&rsquo;s, carried forward).</p>
                )}
              </section>
            )}
          </div>
        )}
        <div className="trade-cols">
          {SIDES.map((s) => {
            const other: Side = s === "a" ? "b" : "a";
            return (
              <SideCard
                key={s}
                side={s}
                team={state.team[s]}
                teams={teams}
                otherTeam={state.team[other]}
                onTeam={(org) => setTeam(s, org)}
                players={players(s)}
                loading={loading}
                exclude={exclude}
                onAdd={(r) => update({ sends: { ...state.sends, [s]: [...state.sends[s], r.id].slice(0, MAX_PER_SIDE) } })}
                onRemove={(id) => update({ sends: { ...state.sends, [s]: state.sends[s].filter((x) => x !== id) } })}
              />
            );
          })}
        </div>
      </main>
      <KeyboardBar showKeys={false} />
    </>
  );
}
