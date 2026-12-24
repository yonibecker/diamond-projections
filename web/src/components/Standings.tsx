"use client";

import Link from "next/link";
import { useMemo } from "react";
import type { TeamsResponse } from "@/lib/types";
import { DIVISIONS, GAMES, WIN_SD, standings } from "@/lib/standings";
import { useMeta } from "@/lib/hooks";
import { fmtWar } from "@/lib/format";

const pct = (p: number) => (p >= 0.995 ? ">99%" : p > 0 && p < 0.005 ? "<1%" : `${Math.round(p * 100)}%`);

/** Projected standings by division, from each club's rostered next-season WAR. */
export function Standings({ data }: { data: TeamsResponse }) {
  const { data: meta } = useMeta();
  const progress = meta?.season_progress ?? null;
  const rows = useMemo(() => standings(data.items, progress), [data, progress]);
  const live = !!progress && Object.keys(progress.records).length > 0;
  const by = new Map(rows.map((r) => [r.org, r]));
  const team = new Map(data.items.map((t) => [t.org, t]));
  const leagueAvg = rows.length ? rows.reduce((a, r) => a + r.war, 0) / rows.length : 0;
  return (
    <>
      <div className="standings">
        {DIVISIONS.map((d) => {
          const xs = d.orgs
            .map((o) => by.get(o))
            .filter((r): r is NonNullable<typeof r> => !!r)
            .sort((a, b) => b.wins - a.wins);
          const lead = xs[0]?.wins ?? 0;
          return (
            <section key={d.name} className="trade-team">
              <div className="section-title" style={{ marginTop: 0 }}>
                {d.name}
              </div>
              <table className="grid compact">
                <thead>
                  <tr>
                    <th scope="col">Team</th>
                    <th scope="col" className="num" title="Projected record">
                      W–L
                    </th>
                    <th scope="col" className="num" title="Games behind the division leader">
                      GB
                    </th>
                    <th scope="col" className="num" title="Chance of winning the division">
                      Div
                    </th>
                    <th
                      scope="col"
                      className="num"
                      title="Chance of a playoff spot (3 division winners + 3 wild cards per league)"
                    >
                      Playoffs
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {xs.map((r) => {
                    const t = team.get(r.org)!;
                    const w = Math.round(r.wins);
                    return (
                      <tr key={r.org}>
                        <td>
                          <Link href={`/teams/${r.org}`} className="team-link">
                            {t.logo_url && (
                              // eslint-disable-next-line @next/next/no-img-element
                              <img src={t.logo_url} alt="" width={16} height={16} loading="lazy" />
                            )}
                            <span>{r.org}</span>
                          </Link>
                          <span className="sub">{fmtWar(r.war)} roster WAR</span>
                        </td>
                        <td className="num strong">
                          {w}–{GAMES - w}
                        </td>
                        <td className="num dim">{lead - r.wins < 0.05 ? "—" : fmtWar(lead - r.wins)}</td>
                        <td className="num">{pct(r.p_division)}</td>
                        <td className={`num${r.p_playoffs >= 0.5 ? " surplus-pos" : ""}`}>{pct(r.p_playoffs)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </section>
          );
        })}
      </div>
      <p className="note">
        {live && (
          <>
            Wins so far count as they are; the {Math.round(progress.remaining * 100)}% of {progress.season} still to play is
            projected as below.{" "}
          </>
        )}
        {live ? "Full-season pace" : "Wins"} = 81 + the club&rsquo;s rostered {data.next_season ?? "next-season"} WAR above the league average (
        {fmtWar(leagueAvg)}), so 1 WAR ≈ 1 win and the league stays at .500 while free agents are unsigned. Rosters are
        players on pre-arb, arb and guaranteed deals today, so clubs with open spots project low until they sign
        someone; try moves in the Planner. Odds come from 10,000 simulated seasons with each club&rsquo;s wins spread
        ±{WIN_SD} (one standard deviation{live ? ", less as games are played" : ""}) around its projection.
      </p>
    </>
  );
}
