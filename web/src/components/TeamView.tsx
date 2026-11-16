"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useTeam } from "@/lib/hooks";
import type { Position, RankingRow, RosterRow } from "@/lib/types";
import { CONTRACT_LABEL } from "@/lib/labels";
import { fmtMoney, fmtWar } from "@/lib/format";
import { Avatar, StatusChip } from "./bits";
import { TopBar } from "./TopBar";
import { KeyboardBar } from "./KeyboardBar";

const GROUPS: { label: string; positions: Position[] }[] = [
  { label: "Lineup", positions: ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "TWP"] },
  { label: "Rotation", positions: ["SP"] },
  { label: "Bullpen", positions: ["RP"] },
];

const surplusCls = (n: number) => (n >= 0 ? "surplus-pos" : "surplus-neg");

function PlayerCell({ r }: { r: RankingRow }) {
  return (
    <Link href={`/?player=${r.id}`} className="player-link">
      <Avatar src={r.headshot_url} name={r.name} className="avatar sm" />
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

export function TeamView() {
  const params = useParams<{ org: string }>();
  const org = (params?.org ?? "").toUpperCase();
  const { data, error, loading } = useTeam(org || null);
  const t = data?.summary;
  const season = data?.next_season ?? null;

  return (
    <>
      <TopBar />
      <main className="page">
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
                <div className="k">Farm surplus</div>
                <div className={`v ${surplusCls(t.farm_surplus_m)}`}>{fmtMoney(t.farm_surplus_m)}</div>
              </div>
            </div>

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
                {data.prospects.length > 0 && (
                  <p className="note">
                    <StatusChip status="prospect" /> rookie-eligible players in the org, including any on the 40-man
                    roster.
                  </p>
                )}
              </section>
            </div>
          </>
        )}
      </main>
      <KeyboardBar showKeys={false} />
    </>
  );
}
