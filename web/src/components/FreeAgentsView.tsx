"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import { useFreeAgents } from "@/lib/hooks";
import { fmtWar } from "@/lib/format";
import { Avatar } from "./bits";
import { TopBar } from "./TopBar";
import { KeyboardBar } from "./KeyboardBar";

const money = (n: number) => `$${fmtWar(n, n >= 100 ? 0 : 1)}M`;
const KINDS = ["All", "Hitters", "Starters", "Relievers"] as const;

/** This offseason's MLB free agents with fair contract values by length. */
export function FreeAgentsView() {
  const { data, error, loading } = useFreeAgents();
  const [kind, setKind] = useState<(typeof KINDS)[number]>("All");
  const items = useMemo(
    () =>
      (data?.items ?? []).filter((r) =>
        kind === "All"
          ? true
          : kind === "Hitters"
            ? r.player_type === "hitter"
            : kind === "Starters"
              ? r.position === "SP"
              : r.position === "RP",
      ),
    [data, kind],
  );
  const first = data?.first_season;
  const lengths = [1, 2, 3, 4, 5, 6];
  return (
    <>
      <TopBar />
      <main className="page">
        <header className="page-head">
          <h1>Free agents</h1>
          <p className="lede">
            MLB free agents this offseason, by projected WAR over the next three seasons. A fair contract is the
            player&rsquo;s summed mean WAR over the deal times ${data?.war_dollar_rate_m ?? 8}M per WAR, spread evenly
            (AAV). Aging is already in the projections; market inflation, deferrals and the qualifying offer are not.
          </p>
        </header>
        <div className="sort-group team-tabs" role="tablist" aria-label="Player type">
          {KINDS.map((k) => (
            <button key={k} role="tab" aria-selected={kind === k} className={`sort-btn${kind === k ? " active" : ""}`} onClick={() => setKind(k)}>
              {k}
            </button>
          ))}
        </div>
        {error && <div className="error-box">Couldn’t load free agents: {error.message}</div>}
        {loading && <p className="dim">Loading…</p>}
        {data && (
          <div className="grid-wrap">
            <table className="grid fa">
              <thead>
                <tr>
                  <th scope="col" className="num">#</th>
                  <th scope="col">Player</th>
                  <th scope="col">Pos</th>
                  <th scope="col" className="num">Age</th>
                  {[0, 1, 2].map((k) => (
                    <th key={k} scope="col" className="num" title="Mean projected fWAR">
                      {first ? first + k : `Y${k + 1}`}
                    </th>
                  ))}
                  <th scope="col" className="num" title="Mean fWAR, next 3 seasons (p10–p90)">3-yr</th>
                  {lengths.map((n) => (
                    <th key={n} scope="col" className="num" title={`Fair AAV for a ${n}-year deal`}>
                      {n}y AAV
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {items.map((r, i) => (
                  <tr key={r.id}>
                    <td className="num dim">{i + 1}</td>
                    <td>
                      <Link href={`/?player=${r.id}`} className="player-link">
                        <Avatar src={r.headshot_url} name={r.name} className="avatar sm" />
                        <span>{r.name}</span>
                      </Link>
                    </td>
                    <td className="dim">{r.position}</td>
                    <td className="num">{fmtWar(r.age)}</td>
                    {[0, 1, 2].map((k) => (
                      <td key={k} className="num">{fmtWar(r.war_by_season[k] ?? 0)}</td>
                    ))}
                    <td className="num strong">
                      {fmtWar(r.war_3yr.mean)}
                      <span className="sub-range">
                        {fmtWar(r.war_3yr.p10, 0)}–{fmtWar(r.war_3yr.p90, 0)}
                      </span>
                    </td>
                    {lengths.map((n) => {
                      const f = r.fair_contracts[n - 1];
                      return (
                        <td key={n} className="num" title={f ? `${fmtWar(f.war)} WAR over ${n} years` : undefined}>
                          {f ? money(f.aav_m) : "—"}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
            {!items.length && <p className="dim">No free agents in this group.</p>}
          </div>
        )}
      </main>
      <KeyboardBar showKeys={false} />
    </>
  );
}
