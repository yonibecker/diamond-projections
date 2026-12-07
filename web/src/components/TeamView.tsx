"use client";

import Link from "next/link";
import { useMemo } from "react";
import { useUrlParam } from "@/lib/urlState";
import { useParams } from "next/navigation";
import { api } from "@/lib/api";
import { useFreeAgents, useResource, useTeam, useTeams } from "@/lib/hooks";
import type { FortyManRow, Position, RankingRow, RosterRow, TeamResponse, TeamsResponse } from "@/lib/types";
import { CONTRACT_LABEL } from "@/lib/labels";
import { fmtMoney, fmtWar } from "@/lib/format";
import { Avatar } from "./bits";
import { TopBar } from "./TopBar";
import { KeyboardBar } from "./KeyboardBar";

const GROUPS: { label: string; positions: Position[] }[] = [
  { label: "Lineup", positions: ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "TWP"] },
  { label: "Rotation", positions: ["SP"] },
  { label: "Bullpen", positions: ["RP"] },
];
const NEED_POSITIONS: Position[] = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "SP", "RP"];
const TABS = ["Roster", "Farm", "Payroll", "Needs & targets"] as const;
type Tab = (typeof TABS)[number];

const surplusCls = (n: number) => (n >= 0 ? "surplus-pos" : "surplus-neg");
const money = (n: number) => `$${fmtWar(n, n >= 100 ? 0 : 1)}M`;

function PlayerCell({ r }: { r: { id: string; name: string; headshot_url?: string | null } }) {
  return (
    <Link href={`/?player=${r.id}`} className="player-link">
      <Avatar src={r.headshot_url ?? null} name={r.name} className="avatar sm" />
      <span>{r.name}</span>
    </Link>
  );
}

function RosterTable({ rows, season }: { rows: RosterRow[]; season: number | null }) {
  return (
    <table className="grid roster">
      <thead>
        <tr>
          <th scope="col">Player</th>
          <th scope="col">Pos</th>
          <th scope="col" className="num">Age</th>
          <th scope="col">Contract</th>
          <th scope="col" className="num" title={`Mean projected fWAR in ${season ?? "the next season"}`}>
            {season ?? "Next"} WAR
          </th>
          <th scope="col" className="num" title="Mean fWAR over the next 3 seasons">3-yr</th>
          <th scope="col" className="num" title="Mean rest-of-career fWAR">RoC</th>
          <th scope="col" className="num" title="Mean surplus value, $M">Surplus</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.id}>
            <td><PlayerCell r={r} /></td>
            <td className="dim">{r.position}</td>
            <td className="num">{fmtWar(r.age)}</td>
            <td className="dim">{CONTRACT_LABEL[r.contract_status]}</td>
            <td className="num strong">{fmtWar(r.war_next)}</td>
            <td className="num">{fmtWar(r.war_3yr.mean)}</td>
            <td className="num">{fmtWar(r.roc_war.mean)}</td>
            <td className={`num ${surplusCls(r.surplus_m.mean)}`}>{fmtMoney(r.surplus_m.mean)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function RosterTab({ data }: { data: TeamResponse }) {
  const season = data.next_season;
  return (
    <div className="team-cols">
      <section>
        <h2 className="section-title">
          Projected roster <span className="aside">pre-arb, arb and guaranteed contracts</span>
        </h2>
        {GROUPS.map((g) => {
          const rows = data.roster.filter((r) => g.positions.includes(r.position));
          if (!rows.length) return null;
          const total = rows.reduce((a, r) => a + r.war_next, 0);
          return (
            <div key={g.label} className="grid-wrap">
              <h3 className="group-title">
                {g.label}
                <span className="aside">
                  {rows.length} · {fmtWar(total)} WAR in {season ?? "next season"}
                </span>
              </h3>
              <RosterTable rows={rows} season={season} />
            </div>
          );
        })}
        {!data.roster.length && <p className="dim">No players under MLB contract.</p>}
      </section>
      <section>
        <h2 className="section-title">
          Non-tender candidates <span className="aside">tender deadline: late November</span>
        </h2>
        <p className="note" style={{ marginTop: 0 }}>
          Arb-eligible players whose expected {season} salary is at least 80% of their expected value (WAR × $8M).
          &ldquo;Non-tender&rdquo; means the surplus model already lets them go.
        </p>
        {data.non_tender.length ? (
          <div className="grid-wrap">
            <table className="grid">
              <thead>
                <tr>
                  <th scope="col">Player</th>
                  <th scope="col">Pos</th>
                  <th scope="col" className="num" title={`Mean projected fWAR in ${season}`}>WAR</th>
                  <th scope="col" className="num" title="Expected value: WAR × $8M">Value</th>
                  <th scope="col" className="num" title="Expected arb salary (known figure, or modeled)">Salary</th>
                  <th scope="col">Call</th>
                </tr>
              </thead>
              <tbody>
                {data.non_tender.map((r) => (
                  <tr key={r.id}>
                    <td><PlayerCell r={r} /></td>
                    <td className="dim">{r.position}</td>
                    <td className="num">{fmtWar(r.next.war)}</td>
                    <td className="num">{money(r.next.value_m)}</td>
                    <td className="num">{money(r.next.cost_m)}</td>
                    <td className={r.next.decision === "non-tendered" ? "surplus-neg" : "dim"}>
                      {r.next.decision === "non-tendered" ? "Non-tender" : "Borderline"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="dim">No arb-eligible player is close to the line.</p>
        )}
        {data.summary.forty_man_count != null && <FortyMan data={data} />}
      </section>
    </div>
  );
}

const optionsCell = (o: FortyManRow["options"]) =>
  !o.optionable ? (
    <span className="dim" title="5+ years of MLB service: he must consent to an option">Consent</span>
  ) : o.left === 0 ? (
    <span className="surplus-neg">Out</span>
  ) : (
    `${o.left} left`
  );

/** The 40-man roster with options, out of options first. */
function FortyMan({ data }: { data: TeamResponse }) {
  const n = data.summary.forty_man_count ?? 0;
  const out = data.forty_man.filter((r) => r.options.optionable && r.options.left === 0).length;
  return (
    <>
      <h2 className="section-title" style={{ marginTop: 24 }}>
        40-man roster{" "}
        <span className={`aside${n >= 40 ? " surplus-neg" : ""}`}>
          {n} of 40{n >= 40 ? " · full" : ` · ${40 - n} open`}
          {out > 0 ? ` · ${out} out of options` : ""}
        </span>
      </h2>
      <p className="note" style={{ marginTop: 0 }}>
        A player out of options can&rsquo;t be sent to the minors without clearing waivers. An option year is a season
        with 20+ days on optional assignment (MLB transactions since 2010); a fourth option year isn&rsquo;t modeled.
      </p>
      <div className="grid-wrap">
        <table className="grid">
          <thead>
            <tr>
              <th scope="col">Player</th>
              <th scope="col">Pos</th>
              <th scope="col">Options</th>
              <th scope="col">Used</th>
              <th scope="col" className="num" title={`Mean projected fWAR in ${data.next_season}`}>WAR</th>
            </tr>
          </thead>
          <tbody>
            {data.forty_man.map((r) => (
              <tr key={r.id}>
                <td><PlayerCell r={r} /></td>
                <td className="dim">{r.position}</td>
                <td>{optionsCell(r.options)}</td>
                <td className="dim mono">{r.options.used.length ? r.options.used.join(", ") : "—"}</td>
                <td className="num">{fmtWar(r.war_next)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function FarmTab({ data }: { data: TeamResponse }) {
  const draft = data.next_season ? data.next_season - 1 : null;
  return (
    <div className="team-cols">
      <section>
        <h2 className="section-title">
          Top prospects <span className="aside">by expected rest-of-career WAR</span>
        </h2>
        <div className="grid-wrap">
          <table className="grid prospects">
            <thead>
              <tr>
                <th scope="col" className="num">#</th>
                <th scope="col">Player</th>
                <th scope="col">Pos</th>
                <th scope="col" className="num">Age</th>
                <th scope="col">Lvl</th>
                <th scope="col" className="num" title="Mean rest-of-career fWAR (p10–p90)">RoC</th>
                <th scope="col" className="num" title="Mean surplus value, $M">Surplus</th>
                <th scope="col" className="num" title="Overall rank by RoC fWAR">Rank</th>
              </tr>
            </thead>
            <tbody>
              {data.prospects.map((r, i) => (
                <tr key={r.id}>
                  <td className="num dim">{i + 1}</td>
                  <td><PlayerCell r={r} /></td>
                  <td className="dim">{r.position}</td>
                  <td className="num">{fmtWar(r.age)}</td>
                  <td className="dim">{r.level}</td>
                  <td className="num">
                    <span className="strong">{fmtWar(r.roc_war.mean)}</span>
                    <span className="sub-range">
                      {fmtWar(r.roc_war.p10, 0)}–{fmtWar(r.roc_war.p90, 0)}
                    </span>
                  </td>
                  <td className={`num ${surplusCls(r.surplus_m.mean)}`}>{fmtMoney(r.surplus_m.mean)}</td>
                  <td className="num dim">{r.ranks.roc_war}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {!data.prospects.length && <p className="dim">No ranked prospects.</p>}
        </div>
      </section>
      <section>
        <h2 className="section-title">
          Rule 5 protection <span className="aside">{draft ? `December ${draft} draft` : ""}</span>
        </h2>
        <p className="note" style={{ marginTop: 0 }}>
          Eligible players not on the 40-man roster, best first. Eligibility is approximate: four drafts after
          signing at 18 or younger, three at 19 or older, with the first pro season standing in for an international
          signing date. 40-man membership comes from saved payroll pages, MLB service and 40-man transactions, so a
          recent addition can still appear here.
        </p>
        {data.rule5.length ? (
          <div className="grid-wrap">
            <table className="grid">
              <thead>
                <tr>
                  <th scope="col">Player</th>
                  <th scope="col">Pos</th>
                  <th scope="col" className="num">Age</th>
                  <th scope="col">Lvl</th>
                  <th scope="col" className="num" title="Mean rest-of-career fWAR">RoC</th>
                  <th scope="col">Eligible</th>
                </tr>
              </thead>
              <tbody>
                {data.rule5.map((r) => (
                  <tr key={r.id}>
                    <td><PlayerCell r={r} /></td>
                    <td className="dim">{r.position}</td>
                    <td className="num">{fmtWar(r.age)}</td>
                    <td className="dim">{r.level}</td>
                    <td className="num strong">{fmtWar(r.roc_war.mean)}</td>
                    <td className={r.newly_eligible ? "surplus-pos" : "dim"}>
                      {r.newly_eligible ? "New this year" : `Since ${r.rule5_eligible_season}`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="dim">No eligible players off the 40-man roster.</p>
        )}
      </section>
    </div>
  );
}

function PayrollTab({ data }: { data: TeamResponse }) {
  const years = data.summary.payroll.map((p) => p.season);
  const [lux, ...rest] = data.cbt_thresholds_m;
  return (
    <section>
      <h2 className="section-title">
        Payroll <span className="aside">expected salary by season, $M · luxury tax uses the CBT charge</span>
      </h2>
      <p className="note" style={{ marginTop: 0 }}>
        Guaranteed money, exercised options and option buyouts, plus pre-arb and arb salaries the model expects the
        club to pay (players it would non-tender are left out). Minor-league salaries, incentives and free agents
        still to sign are not included. Thresholds are 2026&rsquo;s (${lux}M first tier; {rest.map((t) => `$${t}M`).join(", ")}),
        carried forward until a new CBA sets them.
      </p>
      <div className="grid-wrap">
        <table className="grid payroll">
          <thead>
            <tr>
              <th scope="col">Player</th>
              <th scope="col">Pos</th>
              {years.map((y) => (
                <th key={y} scope="col" className="num">{y}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.payroll_rows.map((r) => (
              <tr key={r.id}>
                <td><PlayerCell r={r} /></td>
                <td className="dim">{r.position}</td>
                {years.map((y) => {
                  const c = r.seasons[String(y)];
                  return (
                    <td key={y} className="num" title={c ? `${c.status} · ${c.decision}` : undefined}>
                      {c ? money(c.cost_m) : <span className="dim">—</span>}
                      {c && c.status !== "guaranteed" && <span className="sub">{c.status.replace("_", " ")}</span>}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr>
              <th scope="row" colSpan={2}>Total salary</th>
              {data.summary.payroll.map((p) => (
                <td key={p.season} className="num">{money(p.cost_m)}</td>
              ))}
            </tr>
            <tr>
              <th scope="row" colSpan={2}>Luxury-tax payroll</th>
              {data.summary.payroll.map((p) => (
                <td key={p.season} className="num">{money(p.cbt_m)}</td>
              ))}
            </tr>
            <tr>
              <th scope="row" colSpan={2}>Room under ${lux}M</th>
              {data.summary.payroll.map((p) => (
                <td key={p.season} className={`num ${surplusCls(lux - p.cbt_m)}`}>
                  {lux - p.cbt_m >= 0 ? money(lux - p.cbt_m) : `−${money(p.cbt_m - lux)}`}
                </td>
              ))}
            </tr>
          </tfoot>
        </table>
      </div>
    </section>
  );
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  if (!s.length) return 0;
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Positions where the club's projected next-season WAR trails the league median, with targets elsewhere. */
function NeedsTab({ data, league }: { data: TeamResponse; league: TeamsResponse | undefined }) {
  const org = data.summary.org;
  const needs = useMemo(() => {
    if (!league) return [];
    return NEED_POSITIONS.map((pos) => {
      const mine = data.summary.war_next_by_pos[pos] ?? 0;
      const med = median(league.items.map((t) => t.war_next_by_pos[pos] ?? 0));
      return { pos, mine, med, gap: mine - med };
    })
      .filter((n) => n.gap < 0)
      .sort((a, b) => a.gap - b.gap);
  }, [data, league]);
  const top = needs.slice(0, 3).map((n) => n.pos);
  const targetsKey = top.length ? `targets:${org}:${top.join(",")}` : null;
  const targets = useResource(targetsKey, () =>
    Promise.all(
      top.map((pos) =>
        api.rankings({ position: [pos], contract: ["pre_arb", "arb", "guaranteed"], sort: "war_3yr", limit: 25 }),
      ),
    ),
  );
  const fas = useFreeAgents();
  const lux = data.cbt_thresholds_m[0];
  const room = lux != null && data.summary.payroll[0] ? lux - data.summary.payroll[0].cbt_m : null;
  if (!league) return <p className="dim">Loading league comparison…</p>;
  return (
    <div className="team-cols">
      <section>
        <h2 className="section-title">
          Positional depth <span className="aside">{data.next_season} WAR vs league median</span>
        </h2>
        <table className="grid">
          <thead>
            <tr>
              <th scope="col">Pos</th>
              <th scope="col" className="num">{org}</th>
              <th scope="col" className="num">Median</th>
              <th scope="col" className="num">Gap</th>
            </tr>
          </thead>
          <tbody>
            {NEED_POSITIONS.map((pos) => {
              const mine = data.summary.war_next_by_pos[pos] ?? 0;
              const med = median(league.items.map((t) => t.war_next_by_pos[pos] ?? 0));
              const gap = mine - med;
              return (
                <tr key={pos}>
                  <td className="strong">{pos}</td>
                  <td className="num">{fmtWar(mine)}</td>
                  <td className="num dim">{fmtWar(med)}</td>
                  <td className={`num ${gap >= 0 ? "surplus-pos" : "surplus-neg"}`}>
                    {gap >= 0 ? "+" : "−"}
                    {fmtWar(Math.abs(gap))}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <p className="note">
          Sums of the projected roster&rsquo;s mean WAR at each listed position. A player counts only at his primary
          position.
        </p>
      </section>
      <section>
        <h2 className="section-title">
          Trade targets <span className="aside">biggest gaps · controlled players on other clubs</span>
        </h2>
        {!top.length && <p className="dim">At or above the league median everywhere.</p>}
        {top.map((pos, i) => {
          const rows: RankingRow[] = (targets.data?.[i]?.items ?? []).filter((r) => r.org && r.org !== org).slice(0, 5);
          return (
            <div key={pos} className="grid-wrap">
              <h3 className="group-title">
                {pos}
                <span className="aside">
                  {fmtWar(Math.abs(needs[i].gap))} WAR below median
                </span>
              </h3>
              {targets.loading ? (
                <p className="dim">Loading…</p>
              ) : (
                <table className="grid">
                  <thead>
                    <tr>
                      <th scope="col">Player</th>
                      <th scope="col">Org</th>
                      <th scope="col" className="num">Age</th>
                      <th scope="col" className="num">3-yr</th>
                      <th scope="col" className="num">Surplus</th>
                      <th scope="col"><span className="sr-only">Trade</span></th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr key={r.id}>
                        <td><PlayerCell r={r} /></td>
                        <td className="dim">{r.org}</td>
                        <td className="num">{fmtWar(r.age)}</td>
                        <td className="num strong">{fmtWar(r.war_3yr.mean)}</td>
                        <td className={`num ${surplusCls(r.surplus_m.mean)}`}>{fmtMoney(r.surplus_m.mean)}</td>
                        <td>
                          <Link className="btn" href={`/trade?t1=${org}&t2=${r.org}&b=${r.id}`}>
                            Trade for
                          </Link>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          );
        })}
        {top.length > 0 && (
          <>
            <h2 className="section-title" style={{ marginTop: 24 }}>
              Free-agent fits{" "}
              <span className="aside">
                {room != null
                  ? room >= 0
                    ? `${fmtMoney(room).replace("+", "")} under the ${data.next_season} tax line`
                    : `${fmtMoney(-room).replace("+", "")} over the ${data.next_season} tax line`
                  : ""}
              </span>
            </h2>
            {top.map((pos, i) => {
              const rows = (fas.data?.items ?? [])
                .filter((r) => r.position === pos)
                .sort((a, b) => (b.war_by_season[0] ?? 0) - (a.war_by_season[0] ?? 0))
                .slice(0, 4);
              return (
                <div key={pos} className="grid-wrap">
                  <h3 className="group-title">
                    {pos}
                    <span className="aside">{fmtWar(Math.abs(needs[i].gap))} WAR below median</span>
                  </h3>
                  {fas.loading ? (
                    <p className="dim">Loading…</p>
                  ) : rows.length ? (
                    <table className="grid">
                      <thead>
                        <tr>
                          <th scope="col">Player</th>
                          <th scope="col" className="num">Age</th>
                          <th scope="col" className="num">{data.next_season} WAR</th>
                          <th scope="col" className="num" title="Fair AAV, 1-year deal">1y AAV</th>
                          <th scope="col" className="num" title="Fair AAV, 3-year deal">3y AAV</th>
                          <th scope="col" title="Does a 3-year fair AAV fit under the tax line?">Fits</th>
                        </tr>
                      </thead>
                      <tbody>
                        {rows.map((r) => {
                          const aav3 = r.fair_contracts[2]?.aav_m ?? 0;
                          const fits = room != null && aav3 <= room;
                          return (
                            <tr key={r.id}>
                              <td><PlayerCell r={r} /></td>
                              <td className="num">{fmtWar(r.age)}</td>
                              <td className="num strong">{fmtWar(r.war_by_season[0] ?? 0)}</td>
                              <td className="num">{money(r.fair_contracts[0]?.aav_m ?? 0)}</td>
                              <td className="num">{money(aav3)}</td>
                              <td className={fits ? "surplus-pos" : "surplus-neg"}>{fits ? "Yes" : "Over tax"}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  ) : (
                    <p className="dim">No free agents at {pos}.</p>
                  )}
                </div>
              );
            })}
          </>
        )}
      </section>
    </div>
  );
}

export function TeamView() {
  const params = useParams<{ org: string }>();
  const org = (params?.org ?? "").toUpperCase();
  const { data, error, loading } = useTeam(org || null);
  const { data: league } = useTeams();
  const [tab, setTab] = useUrlParam<Tab>("tab", TABS);
  const t = data?.summary;
  const season = data?.next_season ?? null;
  const pay = t?.payroll[0];

  return (
    <>
      <TopBar />
      <main className="page" id="content">
        <p className="crumb">
          <Link href="/teams">Teams</Link> / {org}
        </p>
        {error && <div className="error-box">Couldn’t load {org}: {error.message}</div>}
        {loading && !data && <p className="dim">Loading…</p>}
        {t && data && (
          <>
            <header className="team-head">
              {t.logo_url && (
                // eslint-disable-next-line @next/next/no-img-element
                <img src={t.logo_url} alt="" width={48} height={48} />
              )}
              <div>
                <h1>{t.name}</h1>
                <p className="dim">
                  {t.roster_count} on the projected roster · {t.players} ranked players in the org ·{" "}
                  <Link href={`/?org=${t.org}`}>see all in Rankings</Link>
                </p>
              </div>
            </header>
            <div className="d-metrics team-metrics">
              <div className="d-metric">
                <div className="k">{season ?? "Next"} roster WAR</div>
                <div className="v">{fmtWar(t.roster_war_next)}</div>
              </div>
              <div className="d-metric">
                <div className="k">Roster 3-yr WAR</div>
                <div className="v">{fmtWar(t.roster_war_3yr)}</div>
              </div>
              <div className="d-metric">
                <div className="k">Org surplus</div>
                <div className={`v ${surplusCls(t.surplus_m)}`}>{fmtMoney(t.surplus_m)}</div>
              </div>
              <div className="d-metric">
                <div className="k">Farm WAR (top 30)</div>
                <div className="v">{fmtWar(t.farm_roc_war)}</div>
              </div>
              <div className="d-metric">
                <div className="k">{season} tax payroll</div>
                <div className="v">{pay ? money(pay.cbt_m) : "—"}</div>
              </div>
            </div>

            <div className="sort-group team-tabs" role="tablist" aria-label="Team sections">
              {TABS.map((x) => (
                <button
                  key={x}
                  role="tab"
                  aria-selected={tab === x}
                  className={`sort-btn${tab === x ? " active" : ""}`}
                  onClick={() => setTab(x)}
                >
                  {x}
                  {x === "Roster" && data.non_tender.length > 0 && <span className="badge">{data.non_tender.length}</span>}
                  {x === "Farm" && data.rule5.some((r) => r.newly_eligible) && (
                    <span className="badge">{data.rule5.filter((r) => r.newly_eligible).length}</span>
                  )}
                </button>
              ))}
            </div>

            {tab === "Roster" && <RosterTab data={data} />}
            {tab === "Farm" && <FarmTab data={data} />}
            {tab === "Payroll" && <PayrollTab data={data} />}
            {tab === "Needs & targets" && <NeedsTab data={data} league={league} />}
          </>
        )}
      </main>
      <KeyboardBar showKeys={false} />
    </>
  );
}
