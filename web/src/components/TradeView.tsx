"use client";

import { useCombo } from "@/lib/useCombo";
import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "next/navigation";
import { api } from "@/lib/api";
import { useFilters, useMeta, usePlayers, useTeams } from "@/lib/hooks";
import { slug, tradeCard } from "@/lib/shareCard";
import { ShareImage } from "./ShareImage";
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
const other = (s: Side): Side => (s === "a" ? "b" : "a");
const signedWar = (n: number) => `${n >= 0 ? "+" : "−"}${fmtWar(Math.abs(n))}`;
const pct = (v: number | null) => (v == null ? "—" : `${Math.round(v * 100)}%`);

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
}

function totals(ps: PlayerDetail[]): Totals {
  return ps.reduce(
    (t, p) => ({ roc: t.roc + p.roc_war.mean, war3: t.war3 + p.war_3yr.mean, surplus: t.surplus + p.surplus_m.mean }),
    { roc: 0, war3: 0, surplus: 0 },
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
      const query =
        term.length >= 2 ? { q: term, org: [org], limit: 8 } : { org: [org], sort: "surplus" as const, limit: 8 };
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
  const open = !!(focused || q.trim());
  const combo = useCombo(shown.length, open, (i) => {
    onAdd(shown[i]);
    setQ("");
  });
  return (
    <div className="trade-search">
      <label className="search wide">
        <span className="sr-only">Add a player this team sends</span>
        <input
          type="search"
          placeholder="Add a player from this organization…"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          onFocus={() => setFocused(true)}
          onBlur={() => setTimeout(() => setFocused(false), 150)}
          autoComplete="off"
          spellCheck={false}
          {...combo.input}
          onKeyDown={(e) => {
            combo.input.onKeyDown(e);
            if (e.key === "Escape") (e.target as HTMLInputElement).blur();
          }}
        />
      </label>
      {open && shown.length > 0 && (
        <ul className="trade-hits" {...combo.list}>
          {shown.map((h, i) => (
            <li key={h.id} role="presentation">
              <button
                {...combo.option(i)}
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

/** One team's block in the builder: pick the club, then the players it sends. */
function TeamBlock({
  label,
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
  label: string;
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
  return (
    <section className="trade-team">
      <div className="trade-team-head">
        <span className="section-title" style={{ margin: 0 }}>
          {label} sends
        </span>
        <select value={team ?? ""} onChange={(e) => onTeam(e.target.value || null)} aria-label={`${label}: team`}>
          <option value="">Select a team…</option>
          {teams.map((o) => (
            <option key={o.value} value={o.value} disabled={o.value === otherTeam}>
              {o.label}
            </option>
          ))}
        </select>
      </div>
      {team ? (
        <Search org={team} onAdd={onAdd} exclude={exclude} />
      ) : (
        <p className="dim trade-empty">Pick a team, then add the players it sends.</p>
      )}
      {loading && !players.length && team && <p className="dim">Loading…</p>}
      {players.length > 0 && (
        <table className="grid compact trade">
          <thead>
            <tr>
              <th scope="col">Player</th>
              <th scope="col" className="num" title="Mean fWAR, next 3 seasons">3-yr</th>
              <th scope="col" className="num" title="Mean rest-of-career fWAR">RoC</th>
              <th scope="col" className="num" title="Mean surplus value, $M (p10 to p90)">Surplus</th>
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
                        {p.position} · {p.level} · {fmtWar(p.age)} · {CONTRACT_LABEL[p.contract_status]}
                        {p.contract?.fa_eligible_season ? ` thru ${p.contract.fa_eligible_season - 1}` : ""}
                      </span>
                    </span>
                  </Link>
                </td>
                <td className="num">{fmtWar(p.war_3yr.mean)}</td>
                <td className="num">{fmtWar(p.roc_war.mean)}</td>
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

/** Trade evaluator: a narrow builder on the left, the verdict in the right-hand panel. */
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
  const { data: league } = useTeams();
  const teams = useMemo(() => (options?.orgs ?? []).filter((o) => o.value !== "FA"), [options]);
  const teamName = (s: Side) => teams.find((o) => o.value === state.team[s])?.label ?? state.team[s] ?? "";

  const all = [...state.sends.a, ...state.sends.b];
  const { byId, loading, error } = usePlayers(all);
  const players = (s: Side) => state.sends[s].map((id) => byId[id]).filter((p): p is PlayerDetail => !!p);
  const exclude = new Set(all);
  const update = (patch: Partial<TradeState>) => writeUrl({ ...state, ...patch });
  const setTeam = (s: Side, org: string | null) =>
    update({ team: { ...state.team, [s]: org }, sends: { ...state.sends, [s]: [] } });

  const pa = players("a");
  const pb = players("b");
  // Team 1 receives what team 2 sends (pb) and gives up pa.
  const ta = totals(pa);
  const tb = totals(pb);
  const net = { surplus: tb.surplus - ta.surplus, war3: tb.war3 - ta.war3, roc: tb.roc - ta.roc };
  const ready = !!state.team.a && !!state.team.b && pa.length > 0 && pb.length > 0 && !loading;
  // 4,000 draws per player and metric: compute once per trade, not on every render.
  const odds = useMemo(() => {
    if (!ready) return null;
    const get = (ids: string[]) => ids.map((id) => byId[id]).filter((p): p is PlayerDetail => !!p);
    const [ga, gb] = [get(state.sends.a), get(state.sends.b)];
    return { surplus: winProbability(gb, ga, "surplus_m"), war3: winProbability(gb, ga, "war3"), roc: winProbability(gb, ga, "roc") };
  }, [ready, byId, state.sends]);
  const winner = (x: number) => teamName(x >= 0 ? "a" : "b");
  const seasons = league?.next_season ? [0, 1, 2].map((k) => league.next_season! + k) : [];
  const teamPayroll = (s: Side, season: number) =>
    league?.items.find((t) => t.org === state.team[s])?.payroll.find((x) => x.season === season)?.cbt_m;
  const lux = league?.cbt_thresholds_m[0];
  const { data: meta } = useMeta();
  const logoOf = (s: Side) => league?.items.find((t) => t.org === state.team[s])?.logo_url ?? null;

  return (
    <>
      <TopBar />
      <div className="filters">
        <span className="filter-label">Trade</span>
        <div className="sort-group" style={{ marginLeft: 0 }}>
          <span className="sort-btn active" aria-current="page">
            Builder
          </span>
          <Link href={state.team.a ? `/trade/finder?team=${state.team.a}` : "/trade/finder"} className="sort-btn">
            Finder
          </Link>
        </div>
        <span className="filter-note" style={{ marginLeft: 0 }}>
          Each team receives what the other sends. Totals add expected values; ranges are per player.
        </span>
      </div>
      <div className="main" id="content" role="main">
        <h1 className="sr-only">Trade evaluator</h1>
        <div style={{ minWidth: 0 }} className="trade-builder">
          {error && <div className="error-box">Couldn’t load players: {error.message}</div>}
          {SIDES.map((s) => (
            <TeamBlock
              key={s}
              label={state.team[s] ? teamName(s) : s === "a" ? "Team 1" : "Team 2"}
              team={state.team[s]}
              teams={teams}
              otherTeam={state.team[other(s)]}
              onTeam={(org) => setTeam(s, org)}
              players={players(s)}
              loading={loading}
              exclude={exclude}
              onAdd={(r) => update({ sends: { ...state.sends, [s]: [...state.sends[s], r.id].slice(0, MAX_PER_SIDE) } })}
              onRemove={(id) => update({ sends: { ...state.sends, [s]: state.sends[s].filter((x) => x !== id) } })}
            />
          ))}
        </div>

        <aside className="detail trade-summary" aria-label="Trade summary">
          {!ready ? (
            <div className="empty">
              {state.team.a && state.team.b
                ? "Add at least one player on each side."
                : "Pick two teams and the players each one sends."}
            </div>
          ) : (
            <>
              <div className="d-head" style={{ display: "block" }}>
                <h2>
                  {Math.abs(net.surplus) < 0.5
                    ? "Even on surplus value"
                    : `${winner(net.surplus)} gain ${fmtMoney(Math.abs(net.surplus)).replace(/^[+−]/, "")}`}
                </h2>
                <div className="d-sub">
                  {teamName("a")} get {pb.map((p) => p.name).join(", ")} · {teamName("b")} get{" "}
                  {pa.map((p) => p.name).join(", ")}
                </div>
                {meta && (
                  <div style={{ marginTop: 10 }}>
                    <ShareImage
                      filename={`trade-${slug(teamName("a"))}-${slug(teamName("b"))}.png`}
                      render={() =>
                        tradeCard(
                          {
                            a: { name: teamName("a"), org: state.team.a, logo: logoOf("a"), gets: pb },
                            b: { name: teamName("b"), org: state.team.b, logo: logoOf("b"), gets: pa },
                            net,
                            oddsA: odds?.surplus ?? null,
                          },
                          { asOf: meta.as_of_date, modelVersion: meta.model_version.replace(/-fixture$/, "") },
                        )
                      }
                    />
                  </div>
                )}
              </div>
              <div className="d-metrics">
                <div className="d-metric">
                  <div className="k">{state.team.a} surplus</div>
                  <div className={`v ${net.surplus >= 0 ? "surplus-pos" : "surplus-neg"}`}>{fmtMoney(net.surplus)}</div>
                </div>
                <div className="d-metric">
                  <div className="k">{state.team.a} next 3</div>
                  <div className="v">{signedWar(net.war3)}</div>
                  <div className="b">WAR</div>
                </div>
                <div className="d-metric">
                  <div className="k">{state.team.a} RoC</div>
                  <div className="v">{signedWar(net.roc)}</div>
                  <div className="b">WAR</div>
                </div>
              </div>

              <div className="section-title">
                Chance each side comes out ahead <span className="aside">4,000 draws</span>
              </div>
              <table className="history">
                <thead>
                  <tr>
                    <th scope="col">Metric</th>
                    <th scope="col" className="num">{state.team.a}</th>
                    <th scope="col" className="num">{state.team.b}</th>
                  </tr>
                </thead>
                <tbody>
                  {(
                    [
                      ["Surplus value", odds?.surplus ?? null],
                      ["Next 3 years WAR", odds?.war3 ?? null],
                      ["Rest-of-career WAR", odds?.roc ?? null],
                    ] as const
                  ).map(([label, v]) => (
                    <tr key={label}>
                      <td>{label}</td>
                      <td className="num">{pct(v)}</td>
                      <td className="num">{v == null ? "—" : pct(1 - v)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div className="foot-note">
                Each player&rsquo;s outcome is drawn from his own projected range, independently of the others.
              </div>

              {seasons.length > 0 && (
                <>
                  <div className="section-title">
                    Payroll effect <span className="aside">salary change · tax payroll after</span>
                  </div>
                  <table className="history">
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
                          <td>{season}</td>
                          {SIDES.map((s) => {
                            const inn = seasonCost(s === "a" ? pb : pa, season);
                            const out = seasonCost(s === "a" ? pa : pb, season);
                            const d = inn.cost - out.cost;
                            const before = teamPayroll(s, season);
                            const after = before == null ? null : before + inn.cbt - out.cbt;
                            const over = lux != null && after != null && after > lux;
                            return (
                              <td key={s} className="num">
                                <span className={d > 0.05 ? "surplus-neg" : d < -0.05 ? "surplus-pos" : undefined}>
                                  {d > 0.05 ? "+" : d < -0.05 ? "−" : "±"}${fmtWar(Math.abs(d))}M
                                </span>
                                {after != null && (
                                  <span className={`sub${over ? " surplus-neg" : ""}`}>
                                    ${fmtWar(after, 0)}M{over ? " · over" : ""}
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
                    <div className="foot-note">First luxury-tax threshold ${lux}M (2026&rsquo;s, carried forward).</div>
                  )}
                </>
              )}
            </>
          )}
        </aside>
      </div>
      <KeyboardBar showKeys={false} />
    </>
  );
}
