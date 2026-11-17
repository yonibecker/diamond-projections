"use client";

import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "next/navigation";
import { api } from "@/lib/api";
import { usePlayer, useTrajectory } from "@/lib/hooks";
import type { RankingRow } from "@/lib/types";
import { CONTRACT_LABEL } from "@/lib/labels";
import { fmtWar } from "@/lib/format";
import { extensionGain, extensionTable } from "@/lib/extension";
import { DetailPanel } from "./DetailPanel";
import { TopBar } from "./TopBar";
import { KeyboardBar } from "./KeyboardBar";

const money = (n: number) => `${n < 0 ? "−" : ""}$${fmtWar(Math.abs(n), Math.abs(n) >= 100 ? 0 : 1)}M`;

function setPlayer(id: string) {
  const sp = new URLSearchParams(window.location.search);
  sp.set("player", id);
  window.history.replaceState(null, "", `${window.location.pathname}?${sp.toString()}`);
}

function PlayerSearch() {
  const [q, setQ] = useState("");
  const [hits, setHits] = useState<RankingRow[]>([]);
  useEffect(() => {
    const term = q.trim();
    if (term.length < 2) {
      setHits([]);
      return;
    }
    let live = true;
    const t = setTimeout(() => {
      api.rankings({ q: term, contract: ["pre_arb", "arb", "guaranteed"], limit: 8 }).then(
        (r) => live && setHits(r.items),
        () => live && setHits([]),
      );
    }, 150);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [q]);
  return (
    <div className="trade-search filter-search">
      <label className="search wide">
        <span className="sr-only">Find a player under club control</span>
        <input
          type="search"
          placeholder="Find a player under club control…"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          autoComplete="off"
          spellCheck={false}
          onKeyDown={(e) => {
            if (e.key === "Enter" && hits[0]) {
              setPlayer(hits[0].id);
              setQ("");
            }
          }}
        />
      </label>
      {hits.length > 0 && (
        <ul className="trade-hits" role="listbox">
          {hits.map((h) => (
            <li key={h.id}>
              <button
                role="option"
                aria-selected={false}
                onClick={() => {
                  setPlayer(h.id);
                  setQ("");
                }}
              >
                <span>{h.name}</span>
                <span className="dim">
                  {h.position} · {h.org ?? "FA"} · {CONTRACT_LABEL[h.contract_status]}
                </span>
                <span className="mono">{fmtWar(h.war_3yr.mean)}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** Extension calculator, in the Rankings layout: break-even table + offer on the left, player panel on the right. */
export function ExtensionView() {
  const sp = useSearchParams();
  const id = sp.get("player");
  const player = usePlayer(id);
  const traj = useTrajectory(id);
  const p = player.data;
  const [years, setYears] = useState(5);
  const [aav, setAav] = useState<number | null>(null);
  const [sheetOpen, setSheetOpen] = useState(false);

  const table = useMemo(() => {
    if (!p || !traj.data?.projected.length) return null;
    const first = traj.data.projected[0].season;
    const war = Array.from({ length: 8 }, (_, k) => traj.data!.projected.find((x) => x.season === first + k)?.mean ?? 0);
    return { first, rows: extensionTable(war, p.surplus.by_season ?? [], first, p.surplus.war_dollar_rate_m) };
  }, [p, traj.data]);
  const row = table?.rows[years - 1];
  const offer = aav ?? (row ? Math.round(row.break_even_aav_m * 0.85 * 10) / 10 : 0);
  const gain = row ? extensionGain(row, offer) : 0;
  const controlled = p && (p.contract_status === "pre_arb" || p.contract_status === "arb");

  return (
    <>
      <TopBar />
      <div className="filters">
        <span className="filter-label">Extensions</span>
        <PlayerSearch />
        <span className="filter-note">
          Break-even AAV: the salary at which an extension leaves the club&rsquo;s expected surplus unchanged.
        </span>
      </div>
      <div className="main">
        <div style={{ minWidth: 0 }} className="trade-builder">
          {player.error && <div className="error-box">Couldn’t load player: {player.error.message}</div>}
          {!id && (
            <section className="trade-team">
              <p className="dim trade-empty">
                Search for a player under club control, or open one from a Rankings panel (&ldquo;Extension
                calculator&rdquo;).
              </p>
            </section>
          )}
          {p && !controlled && (
            <div className="error-box">
              {p.name} is {CONTRACT_LABEL[p.contract_status].toLowerCase()}, not pre-arb or arb, so there are no
              control years to buy out.
            </div>
          )}
          {p && table && row && (
            <>
              <section className="trade-team">
                <div className="trade-team-head">
                  <span className="section-title" style={{ margin: 0 }}>
                    {p.name} · break-even by length
                  </span>
                  <span className="dim" style={{ fontSize: 11 }}>
                    starting {table.first}
                    {p.contract.fa_eligible_season ? ` · FA after ${p.contract.fa_eligible_season - 1}` : ""}
                  </span>
                </div>
                <table className="grid compact">
                  <thead>
                    <tr>
                      <th scope="col" className="num">Yrs</th>
                      <th scope="col" className="num" title="Free-agent seasons the deal buys out">FA yrs</th>
                      <th scope="col" className="num" title="Σ mean projected fWAR over the window">WAR</th>
                      <th scope="col" className="num" title="Expected salaries the club owes without a deal">No-deal cost</th>
                      <th scope="col" className="num" title="AAV at which the club's expected surplus is unchanged">Break-even AAV</th>
                      <th scope="col" className="num">Total</th>
                    </tr>
                  </thead>
                  <tbody>
                    {table.rows.map((r) => (
                      <tr
                        key={r.years}
                        className={`data${r.years === years ? " sel" : ""}`}
                        onClick={() => {
                          setYears(r.years);
                          setAav(null);
                        }}
                      >
                        <td className="num strong">{r.years}</td>
                        <td className="num dim">{r.fa_years}</td>
                        <td className="num">{fmtWar(r.war)}</td>
                        <td className="num">{money(r.status_quo_cost_m)}</td>
                        <td className="num strong">{money(r.break_even_aav_m)}</td>
                        <td className="num">{money(r.break_even_aav_m * r.years)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </section>
              <section className="trade-team">
                <div className="trade-team-head">
                  <span className="section-title" style={{ margin: 0 }}>Try an offer</span>
                </div>
                <div className="ext-form">
                  <label>
                    Years
                    <input
                      type="number"
                      min={1}
                      max={8}
                      value={years}
                      onChange={(e) => {
                        setYears(Math.min(8, Math.max(1, Number(e.target.value) || 1)));
                        setAav(null);
                      }}
                    />
                  </label>
                  <label>
                    AAV ($M)
                    <input type="number" min={0} step={0.5} value={offer} onChange={(e) => setAav(Number(e.target.value) || 0)} />
                  </label>
                </div>
                <dl className="d-facts ext-facts">
                  <dt>Total</dt>
                  <dd>
                    {money(offer * years)} over {years} years
                  </dd>
                  <dt>Vs break-even</dt>
                  <dd>
                    {row.break_even_aav_m > 0
                      ? `${Math.round(Math.abs(1 - offer / row.break_even_aav_m) * 100)}% ${offer <= row.break_even_aav_m ? "below" : "above"}`
                      : "—"}
                  </dd>
                  <dt>Club surplus vs no deal</dt>
                  <dd className={gain >= 0 ? "surplus-pos" : "surplus-neg"}>{money(gain)}</dd>
                  <dt>Player pay vs no deal</dt>
                  <dd className={-gain >= 0 ? "surplus-pos" : "surplus-neg"}>{money(-gain)} (expected)</dd>
                </dl>
                <p className="note">
                  On expected values the break-even AAV is also the player&rsquo;s expected pay without a deal, so both
                  sides are indifferent there. Real extensions land below it: the player trades upside for guaranteed
                  money. The offer starts 15% below break-even as an example.
                </p>
              </section>
            </>
          )}
          {p && controlled && !table && <p className="dim">Loading projections…</p>}
        </div>
        <DetailPanel id={id} open={sheetOpen} onClose={() => setSheetOpen(false)} />
      </div>
      <KeyboardBar showKeys={false} />
    </>
  );
}
