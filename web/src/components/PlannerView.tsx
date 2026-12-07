"use client";

import { useCombo } from "@/lib/useCombo";
import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "next/navigation";
import { api } from "@/lib/api";
import { useFilters, useFreeAgents, usePlayers, useTeam, useTeams, useTrajectories } from "@/lib/hooks";
import { seasonCost } from "@/lib/trade";
import type { FreeAgentRow, Position, RankingRow } from "@/lib/types";
import { fmtMoney, fmtWar } from "@/lib/format";
import { Avatar, NumberInput } from "./bits";
import { GAMES, standings } from "@/lib/standings";
import { TopBar } from "./TopBar";
import { KeyboardBar } from "./KeyboardBar";

const POSITIONS: Position[] = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "SP", "RP"];
const money = (n: number) => `$${fmtWar(n, Math.abs(n) >= 100 ? 0 : 1)}M`;
const signed = (n: number, d = 1) => `${n >= 0 ? "+" : "−"}${fmtWar(Math.abs(n), d)}`;

interface Signing {
  id: string;
  years: number;
  aav: number;
}

interface Plan {
  team: string | null;
  out: string[];
  inn: string[];
  sign: Signing[];
}

function parsePlan(sp: URLSearchParams): Plan {
  const list = (k: string) => (sp.get(k) ?? "").split(",").filter(Boolean);
  return {
    team: sp.get("team")?.toUpperCase() || null,
    out: list("out"),
    inn: list("in"),
    sign: list("sign")
      .map((x) => x.split("~"))
      .filter((x) => x.length === 3)
      .map(([id, y, a]) => ({ id, years: Math.max(1, Math.min(10, Number(y) || 1)), aav: Math.max(0, Number(a) || 0) })),
  };
}

function writePlan(p: Plan) {
  const sp = new URLSearchParams();
  if (p.team) sp.set("team", p.team);
  if (p.out.length) sp.set("out", p.out.join(","));
  if (p.inn.length) sp.set("in", p.inn.join(","));
  if (p.sign.length) sp.set("sign", p.sign.map((s) => `${s.id}~${s.years}~${s.aav}`).join(","));
  const qs = sp.toString().replace(/%2C/gi, ",").replace(/%7E/gi, "~");
  window.history.replaceState(null, "", `${window.location.pathname}${qs ? `?${qs}` : ""}`);
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  if (!s.length) return 0;
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Search box for trade targets (other orgs) or free agents (from the board). */
function AddSearch({
  placeholder,
  find,
  onAdd,
}: {
  placeholder: string;
  find: (q: string) => Promise<{ id: string; name: string; sub: string; right: string }[]>;
  onAdd: (id: string) => void;
}) {
  const [q, setQ] = useState("");
  const [hits, setHits] = useState<{ id: string; name: string; sub: string; right: string }[]>([]);
  useEffect(() => {
    const term = q.trim();
    if (term.length < 2) {
      setHits([]);
      return;
    }
    let live = true;
    const t = setTimeout(() => find(term).then((h) => live && setHits(h), () => live && setHits([])), 150);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [q, find]);
  const add = (id: string) => {
    onAdd(id);
    setQ("");
  };
  const combo = useCombo(hits.length, true, (i) => add(hits[i].id));
  return (
    <div className="trade-search">
      <label className="search wide">
        <span className="sr-only">{placeholder}</span>
        <input
          type="search"
          placeholder={placeholder}
          value={q}
          onChange={(e) => setQ(e.target.value)}
          autoComplete="off"
          spellCheck={false}
          {...combo.input}
        />
      </label>
      {hits.length > 0 && (
        <ul className="trade-hits" {...combo.list}>
          {hits.map((h, i) => (
            <li key={h.id} role="presentation">
              <button {...combo.option(i)} onClick={() => add(h.id)}>
                <span>{h.name}</span>
                <span className="dim">{h.sub}</span>
                <span className="mono">{h.right}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

const record = (w: number) => `${Math.round(w)}–${GAMES - Math.round(w)}`;

/** Offseason planner: a club's roster with moves applied, and what they do to WAR and payroll. */
export function PlannerView() {
  const sp = useSearchParams();
  const plan = useMemo(() => parsePlan(new URLSearchParams(sp.toString())), [sp]);
  const org = plan.team;
  const { data: options } = useFilters();
  const teams = useMemo(() => (options?.orgs ?? []).filter((o) => o.value !== "FA"), [options]);
  const { data: team } = useTeam(org);
  const { data: league } = useTeams();
  const fa = useFreeAgents();
  const { byId: ins } = usePlayers(plan.inn);
  const trajs = useTrajectories(plan.inn);
  const update = (patch: Partial<Plan>) => writePlan({ ...plan, ...patch });

  const first = team?.next_season ?? null;
  const seasons = first ? [first, first + 1, first + 2] : [];
  const faById = useMemo(() => new Map((fa.data?.items ?? []).map((r) => [r.id, r])), [fa.data]);
  const out = new Set(plan.out);
  const roster = team?.roster ?? [];
  const kept = roster.filter((r) => !out.has(r.id));
  const removed = roster.filter((r) => out.has(r.id));
  const acquired = plan.inn.map((id) => ins[id]).filter(Boolean);
  const signings = plan.sign.map((s) => ({ ...s, row: faById.get(s.id) })).filter((s): s is Signing & { row: FreeAgentRow } => !!s.row);
  const lux = team?.cbt_thresholds_m[0];

  // Next-season WAR by position, before and after.
  const pos = useMemo(() => {
    const before: Record<string, number> = { ...(team?.summary.war_next_by_pos ?? {}) };
    const after: Record<string, number> = { ...before };
    for (const r of removed) after[r.position] = (after[r.position] ?? 0) - r.war_next;
    for (const p of acquired) {
      const w = trajs[p.id]?.projected.find((x) => x.season === first)?.mean ?? 0;
      after[p.position] = (after[p.position] ?? 0) + w;
    }
    for (const s of signings) after[s.row.position] = (after[s.row.position] ?? 0) + (s.row.war_by_season[0] ?? 0);
    return { before, after };
  }, [team, removed, acquired, signings, trajs, first]);
  const sum = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + b, 0);
  const war3Before = team?.summary.roster_war_3yr ?? 0;
  const war3After =
    war3Before -
    removed.reduce((a, r) => a + r.war_3yr.mean, 0) +
    acquired.reduce((a, p) => a + p.war_3yr.mean, 0) +
    signings.reduce((a, s) => a + s.row.war_by_season.slice(0, 3).reduce((x, y) => x + y, 0), 0);

  // Projected record and playoff odds, now and with the plan (other clubs unchanged).
  const warDelta = sum(pos.after) - sum(pos.before);
  const outlook = useMemo(() => {
    if (!league || !org) return null;
    const now = standings(league.items).find((t) => t.org === org);
    const plan = standings(
      league.items.map((t) => (t.org === org ? { ...t, roster_war_next: t.roster_war_next + warDelta } : t)),
    ).find((t) => t.org === org);
    return now && plan ? { now, plan } : null;
  }, [league, org, warDelta]);

  // Luxury-tax payroll by season, before and after.
  const payroll = seasons.map((season) => {
    const before = team?.summary.payroll.find((x) => x.season === season)?.cbt_m ?? 0;
    const outCost = removed.reduce((a, r) => {
      const c = team?.payroll_rows.find((x) => x.id === r.id)?.seasons[String(season)];
      return a + (c?.cbt_m ?? 0);
    }, 0);
    const inCost = seasonCost(acquired, season).cbt;
    const signCost = signings.reduce((a, s) => a + (season < (first ?? 0) + s.years ? s.aav : 0), 0);
    return { season, before, after: before - outCost + inCost + signCost };
  });

  const findTargets = useMemo(
    () => async (q: string) =>
      (await api.rankings({ q, contract: ["pre_arb", "arb", "guaranteed"], limit: 10 })).items
        .filter((r: RankingRow) => r.org && r.org !== org && !plan.inn.includes(r.id))
        .slice(0, 8)
        .map((r) => ({ id: r.id, name: r.name, sub: `${r.position} · ${r.org} · ${fmtWar(r.age)}`, right: fmtWar(r.war_3yr.mean) })),
    [org, plan.inn],
  );
  const findFA = useMemo(
    () => async (q: string) => {
      const needle = q.toLowerCase();
      return (fa.data?.items ?? [])
        .filter((r) => r.name.toLowerCase().includes(needle) && !plan.sign.some((s) => s.id === r.id))
        .slice(0, 8)
        .map((r) => ({
          id: r.id,
          name: r.name,
          sub: `${r.position} · ${fmtWar(r.age)} · 3y ${money(r.fair_contracts[2]?.aav_m ?? 0)}`,
          right: fmtWar(r.war_by_season[0] ?? 0),
        }));
    },
    [fa.data, plan.sign],
  );

  return (
    <>
      <TopBar />
      <div className="filters">
        <span className="filter-label">Planner</span>
        <select
          className="team-select"
          value={org ?? ""}
          onChange={(e) => writePlan({ team: e.target.value || null, out: [], inn: [], sign: [] })}
          aria-label="Team"
        >
          <option value="">Select a team…</option>
          {teams.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </select>
        {(plan.out.length > 0 || plan.inn.length > 0 || plan.sign.length > 0) && (
          <button className="clear-btn" onClick={() => update({ out: [], inn: [], sign: [] })}>
            Reset moves
          </button>
        )}
        <span className="filter-note">Moves are saved in the URL, so a plan can be shared.</span>
      </div>
      <div className="main" id="content" role="main">
        <h1 className="sr-only">Roster planner</h1>
        <div style={{ minWidth: 0 }} className="trade-builder">
          {!org && (
            <section className="trade-team">
              <p className="dim trade-empty">Pick a team to start from its projected roster.</p>
            </section>
          )}
          {org && team && (
            <>
              <section className="trade-team">
                <div className="trade-team-head">
                  <span className="section-title" style={{ margin: 0 }}>Sign free agents</span>
                  <span className="dim" style={{ fontSize: 11 }}>salary defaults to his fair 3-year AAV</span>
                </div>
                <AddSearch
                  placeholder="Search free agents…"
                  find={findFA}
                  onAdd={(id) => {
                    const r = faById.get(id);
                    update({ sign: [...plan.sign, { id, years: 3, aav: r?.fair_contracts[2]?.aav_m ?? 0 }] });
                  }}
                />
                {signings.length > 0 && (
                  <table className="grid compact">
                    <thead>
                      <tr>
                        <th scope="col">Player</th>
                        <th scope="col" className="num">{first} WAR</th>
                        <th scope="col" className="num">Years</th>
                        <th scope="col" className="num">AAV $M</th>
                        <th scope="col"><span className="sr-only">Remove</span></th>
                      </tr>
                    </thead>
                    <tbody>
                      {signings.map((s) => (
                        <tr key={s.id}>
                          <td>
                            <span className="player-link">
                              <Avatar src={s.row.headshot_url} name={s.row.name} className="avatar sm" />
                              <span>
                                {s.row.name}
                                <span className="sub">
                                  {s.row.position} · {fmtWar(s.row.age)}
                                </span>
                              </span>
                            </span>
                          </td>
                          <td className="num strong">{fmtWar(s.row.war_by_season[0] ?? 0)}</td>
                          <td className="num">
                            <NumberInput
                              className="cell-input"
                              aria-label={`Years for ${s.row.name}`}
                              min={1}
                              max={10}
                              step={1}
                              value={s.years}
                              onValue={(n) =>
                                update({ sign: plan.sign.map((x) => (x.id === s.id ? { ...x, years: Math.round(n) } : x)) })
                              }
                            />
                          </td>
                          <td className="num">
                            <NumberInput
                              className="cell-input"
                              aria-label={`Salary per year ($M) for ${s.row.name}`}
                              min={0}
                              step={0.5}
                              value={s.aav}
                              onValue={(n) =>
                                update({ sign: plan.sign.map((x) => (x.id === s.id ? { ...x, aav: n } : x)) })
                              }
                            />
                          </td>
                          <td>
                            <button className="icon-btn" aria-label={`Remove ${s.row.name}`} onClick={() => update({ sign: plan.sign.filter((x) => x.id !== s.id) })}>
                              ×
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </section>

              <section className="trade-team">
                <div className="trade-team-head">
                  <span className="section-title" style={{ margin: 0 }}>Acquire by trade</span>
                  <span className="dim" style={{ fontSize: 11 }}>any controlled player on another club</span>
                </div>
                <AddSearch placeholder="Search other clubs' players…" find={findTargets} onAdd={(id) => update({ inn: [...plan.inn, id] })} />
                {acquired.length > 0 && (
                  <table className="grid compact">
                    <tbody>
                      {acquired.map((p) => (
                        <tr key={p.id}>
                          <td>
                            <span className="player-link">
                              <Avatar src={p.headshot_url} name={p.name} className="avatar sm" />
                              <span>
                                {p.name}
                                <span className="sub">
                                  {p.position} · {p.org} · {fmtWar(p.age)}
                                </span>
                              </span>
                            </span>
                          </td>
                          <td className="num strong">
                            {fmtWar(trajs[p.id]?.projected.find((x) => x.season === first)?.mean ?? 0)}
                            <span className="sub">{first} WAR</span>
                          </td>
                          <td className={`num ${p.surplus_m.mean >= 0 ? "surplus-pos" : "surplus-neg"}`}>{fmtMoney(p.surplus_m.mean)}</td>
                          <td>
                            <button className="icon-btn" aria-label={`Remove ${p.name}`} onClick={() => update({ inn: plan.inn.filter((x) => x !== p.id) })}>
                              ×
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </section>

              <section className="trade-team">
                <div className="trade-team-head">
                  <span className="section-title" style={{ margin: 0 }}>Current roster</span>
                  <span className="dim" style={{ fontSize: 11 }}>remove: trade away, release or non-tender</span>
                </div>
                <table className="grid compact">
                  <thead>
                    <tr>
                      <th scope="col">Player</th>
                      <th scope="col" className="num">{first} WAR</th>
                      <th scope="col" className="num">Surplus</th>
                      <th scope="col"><span className="sr-only">Remove</span></th>
                    </tr>
                  </thead>
                  <tbody>
                    {roster.map((r) => {
                      const gone = out.has(r.id);
                      return (
                        <tr key={r.id} className={gone ? "removed" : undefined}>
                          <td>
                            <Link href={`/?player=${r.id}`} className="player-link">
                              <Avatar src={r.headshot_url} name={r.name} className="avatar sm" />
                              <span>
                                {r.name}
                                <span className="sub">
                                  {r.position} · {fmtWar(r.age)}
                                </span>
                              </span>
                            </Link>
                          </td>
                          <td className="num">{fmtWar(r.war_next)}</td>
                          <td className={`num ${r.surplus_m.mean >= 0 ? "surplus-pos" : "surplus-neg"}`}>{fmtMoney(r.surplus_m.mean)}</td>
                          <td>
                            <button
                              className="btn"
                              onClick={() => update({ out: gone ? plan.out.filter((x) => x !== r.id) : [...plan.out, r.id] })}
                            >
                              {gone ? "Keep" : "Remove"}
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </section>
            </>
          )}
        </div>

        <aside className="detail trade-summary" aria-label="Plan summary">
          {!team ? (
            <div className="empty">Pick a team to see its projected roster and payroll.</div>
          ) : (
            <>
              <div className="d-head" style={{ display: "block" }}>
                <h2>{team.summary.name}</h2>
                <div className="d-sub">
                  {kept.length + acquired.length + signings.length} on the projected roster · {removed.length} out ·{" "}
                  {acquired.length} acquired · {signings.length} signed
                </div>
              </div>
              <div className="d-metrics">
                <div className="d-metric">
                  <div className="k">{first} WAR</div>
                  <div className="v">{fmtWar(sum(pos.after))}</div>
                  <div className="b">{signed(sum(pos.after) - sum(pos.before))} vs now</div>
                </div>
                <div className="d-metric">
                  <div className="k">3-yr WAR</div>
                  <div className="v">{fmtWar(war3After)}</div>
                  <div className="b">{signed(war3After - war3Before)} vs now</div>
                </div>
                <div className="d-metric">
                  <div className="k">{first} tax payroll</div>
                  <div className={`v ${lux != null && payroll[0] && payroll[0].after > lux ? "surplus-neg" : ""}`}>
                    {payroll[0] ? money(payroll[0].after) : "—"}
                  </div>
                  <div className="b">{lux != null && payroll[0] ? `${payroll[0].after > lux ? "over" : "under"} $${lux}M` : ""}</div>
                </div>
              </div>

              {outlook && (
                <p className="ext-verdict" style={{ fontSize: 12.5 }}>
                  Projected record <strong>{record(outlook.plan.wins)}</strong>, playoff odds{" "}
                  <strong>{Math.round(outlook.plan.p_playoffs * 100)}%</strong>
                  {Math.abs(warDelta) > 0.05 && (
                    <span className="dim">
                      {" "}
                      (now {record(outlook.now.wins)}, {Math.round(outlook.now.p_playoffs * 100)}%)
                    </span>
                  )}
                  . <span className="dim">Other clubs as they stand; see Teams → Projected standings.</span>
                </p>
              )}

              <div className="section-title">
                {first} WAR by position <span className="aside">after moves · league median</span>
              </div>
              <table className="history">
                <thead>
                  <tr>
                    <th scope="col">Pos</th>
                    <th scope="col" className="num">Now</th>
                    <th scope="col" className="num">Plan</th>
                    <th scope="col" className="num">Median</th>
                  </tr>
                </thead>
                <tbody>
                  {POSITIONS.map((p) => {
                    const med = median((league?.items ?? []).map((t) => t.war_next_by_pos[p] ?? 0));
                    const a = pos.after[p] ?? 0;
                    const b = pos.before[p] ?? 0;
                    return (
                      <tr key={p}>
                        <td>{p}</td>
                        <td className="num">{fmtWar(b)}</td>
                        <td className={`num ${Math.abs(a - b) > 0.05 ? "strong" : ""}`}>{fmtWar(a)}</td>
                        <td className={`num ${a >= med ? "surplus-pos" : "surplus-neg"}`}>{fmtWar(med)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>

              <div className="section-title">
                Luxury-tax payroll <span className="aside">{lux != null ? `first threshold $${lux}M` : ""}</span>
              </div>
              <table className="history">
                <thead>
                  <tr>
                    <th scope="col">Season</th>
                    <th scope="col" className="num">Now</th>
                    <th scope="col" className="num">Plan</th>
                    <th scope="col" className="num">Room</th>
                  </tr>
                </thead>
                <tbody>
                  {payroll.map((x) => (
                    <tr key={x.season}>
                      <td>{x.season}</td>
                      <td className="num">{money(x.before)}</td>
                      <td className="num strong">{money(x.after)}</td>
                      <td className={`num ${lux != null && x.after > lux ? "surplus-neg" : "surplus-pos"}`}>
                        {lux != null ? `${lux - x.after >= 0 ? "" : "−"}${money(Math.abs(lux - x.after))}` : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div className="foot-note">
                Expected values. Trades here only add or remove players; use Trade to value both sides. Signings cost
                their AAV in each year of the deal.
              </div>
            </>
          )}
        </aside>
      </div>
      <KeyboardBar showKeys={false} />
    </>
  );
}
