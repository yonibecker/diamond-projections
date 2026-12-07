"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import { useTeams } from "@/lib/hooks";
import type { TeamSummary } from "@/lib/types";
import { fmtMoney, fmtWar } from "@/lib/format";
import { useUrlParam } from "@/lib/urlState";
import { Standings } from "./Standings";
import { TopBar } from "./TopBar";
import { KeyboardBar } from "./KeyboardBar";

const VIEWS = ["summary", "standings"] as const;

type Col = "name" | "roster_war_next" | "roster_war_3yr" | "surplus_m" | "farm_roc_war" | "farm_surplus_m";

/** Organization totals: one row per club, sortable, linking to its team page. */
export function TeamsView() {
  const { data, error } = useTeams();
  const [view, setView] = useUrlParam("view", VIEWS);
  const [sort, setSort] = useState<{ col: Col; desc: boolean }>({ col: "roster_war_next", desc: true });
  const items = useMemo(() => {
    const xs = [...(data?.items ?? [])];
    const v = (t: TeamSummary) => t[sort.col];
    xs.sort((a, b) => {
      const c = typeof v(a) === "string" ? String(v(a)).localeCompare(String(v(b))) : Number(v(a)) - Number(v(b));
      return sort.desc ? -c : c;
    });
    return xs;
  }, [data, sort]);
  const ranks = useMemo(() => {
    // Rank of each team on every numeric column (1 = best), shown as a small suffix.
    const out: Record<string, Partial<Record<Col, number>>> = {};
    for (const col of ["roster_war_next", "roster_war_3yr", "surplus_m", "farm_roc_war", "farm_surplus_m"] as Col[]) {
      [...(data?.items ?? [])]
        .sort((a, b) => Number(b[col]) - Number(a[col]))
        .forEach((t, i) => ((out[t.org] ??= {})[col] = i + 1));
    }
    return out;
  }, [data]);

  const th = (col: Col, label: string, title: string, num = true) => (
    <th
      scope="col"
      className={`${num ? "num" : ""}${sort.col === col ? " sorted" : ""}`}
      aria-sort={sort.col === col ? (sort.desc ? "descending" : "ascending") : "none"}
      title={title}
    >
      <button onClick={() => setSort((s) => ({ col, desc: s.col === col ? !s.desc : col !== "name" }))}>
        {label}
        {sort.col === col && <span aria-hidden="true">{sort.desc ? " ↓" : " ↑"}</span>}
      </button>
    </th>
  );
  const season = data?.next_season;
  const cell = (t: TeamSummary, col: Col, text: string, cls = "") => (
    <td className={`num ${cls}`}>
      {text}
      <span className="rk">{ranks[t.org]?.[col]}</span>
    </td>
  );

  return (
    <>
      <TopBar />
      <main className="page" id="content">
        <header className="page-head">
          <h1>Teams</h1>
          <p className="lede">
            Organization totals from the same projections as the rankings. The projected roster is every player on a
            pre-arb, arb or guaranteed contract; the farm is each club&rsquo;s 30 best prospects by expected
            rest-of-career WAR. Totals add means, so they are expected values.
          </p>
        </header>
        {error && <div className="error-box">Couldn’t load teams: {error.message}</div>}
        <div className="sort-group team-tabs" role="tablist" aria-label="View">
          {VIEWS.map((v) => (
            <button
              key={v}
              role="tab"
              aria-selected={view === v}
              className={`sort-btn${view === v ? " active" : ""}`}
              onClick={() => setView(v)}
            >
              {v === "summary" ? "Organizations" : "Projected standings"}
            </button>
          ))}
        </div>
        {view === "standings" && data && <Standings data={data} />}
        {view === "summary" && (
          <div className="grid-wrap">
            <table className="grid teams">
              <thead>
                <tr>
                  {th("name", "Team", "Club", false)}
                  {th("roster_war_next", `${season ?? "Next"} WAR`, `Projected roster: summed mean fWAR in ${season ?? "the next season"}`)}
                  {th("roster_war_3yr", "Roster 3-yr", "Projected roster: summed mean fWAR over the next 3 seasons")}
                  {th("surplus_m", "Surplus", "Every org player: summed mean surplus value, $M")}
                  {th("farm_roc_war", "Farm WAR", "Top 30 prospects: summed mean rest-of-career fWAR")}
                  {th("farm_surplus_m", "Farm surplus", "Top 30 prospects: summed mean surplus value, $M")}
                  <th scope="col" className="num" title="Ranked players on the 40-man roster (MLB StatsAPI)">
                    40-man
                  </th>
                  <th scope="col">Top prospect</th>
                </tr>
              </thead>
              <tbody>
                {items.map((t) => (
                  <tr key={t.org}>
                    <td>
                      <Link href={`/teams/${t.org}`} className="team-link">
                        {t.logo_url && (
                          // eslint-disable-next-line @next/next/no-img-element
                          <img src={t.logo_url} alt="" width={18} height={18} loading="lazy" />
                        )}
                        <span>{t.name}</span>
                      </Link>
                    </td>
                    {cell(t, "roster_war_next", fmtWar(t.roster_war_next))}
                    {cell(t, "roster_war_3yr", fmtWar(t.roster_war_3yr))}
                    {cell(t, "surplus_m", fmtMoney(t.surplus_m), t.surplus_m >= 0 ? "surplus-pos" : "surplus-neg")}
                    {cell(t, "farm_roc_war", fmtWar(t.farm_roc_war))}
                    {cell(t, "farm_surplus_m", fmtMoney(t.farm_surplus_m), t.farm_surplus_m >= 0 ? "surplus-pos" : "surplus-neg")}
                    <td className={`num${(t.forty_man_count ?? 0) >= 40 ? " surplus-neg" : ""}`}>
                      {t.forty_man_count ?? "—"}
                    </td>
                    <td className="dim">
                      {t.top_prospect ? (
                        <Link href={`/?player=${t.top_prospect.id}`}>
                          {t.top_prospect.name} <span className="mono">{fmtWar(t.top_prospect.roc_war_mean)}</span>
                        </Link>
                      ) : (
                        "—"
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </main>
      <KeyboardBar showKeys={false} />
    </>
  );
}
