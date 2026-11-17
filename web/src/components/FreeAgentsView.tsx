"use client";

import { useEffect, useMemo, useState } from "react";
import { useFreeAgents } from "@/lib/hooks";
import type { FreeAgentRow } from "@/lib/types";
import { fmtWar } from "@/lib/format";
import { Avatar } from "./bits";
import { DetailPanel } from "./DetailPanel";
import { TopBar } from "./TopBar";
import { KeyboardBar } from "./KeyboardBar";

const money = (n: number) => `$${fmtWar(n, n >= 100 ? 0 : 1)}M`;
const KINDS = ["All", "Hitters", "Starters", "Relievers"] as const;
const SHOWN_YEARS = [1, 3, 5];

function setPlayerParam(id: string) {
  const sp = new URLSearchParams(window.location.search);
  sp.set("player", id);
  window.history.replaceState(null, "", `${window.location.pathname}?${sp.toString()}`);
}

/** Fair contract by length, shown in the detail panel for the selected free agent. */
function FairContracts({ r, rate }: { r: FreeAgentRow; rate: number }) {
  return (
    <>
      <div className="section-title">
        Fair contract <span className="aside">Σ mean WAR × ${rate}M ÷ years</span>
      </div>
      <table className="history">
        <thead>
          <tr>
            <th scope="col">Years</th>
            <th scope="col" className="num">WAR</th>
            <th scope="col" className="num">AAV</th>
            <th scope="col" className="num">Total</th>
          </tr>
        </thead>
        <tbody>
          {r.fair_contracts.map((f) => (
            <tr key={f.years}>
              <td>{f.years}</td>
              <td className="num">{fmtWar(f.war)}</td>
              <td className="num">{money(f.aav_m)}</td>
              <td className="num">{money(f.aav_m * f.years)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

/** This offseason's MLB free agents, in the Rankings layout: compact table + detail panel. */
export function FreeAgentsView() {
  const { data, error, loading } = useFreeAgents();
  const [kind, setKind] = useState<(typeof KINDS)[number]>("All");
  const [selected, setSelected] = useState<string | null>(null);
  const [sheetOpen, setSheetOpen] = useState(false);
  useEffect(() => {
    setSelected(new URLSearchParams(window.location.search).get("player"));
  }, []);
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
  const id = selected ?? items[0]?.id ?? null;
  const row = data?.items.find((r) => r.id === id);
  const first = data?.first_season;
  const pick = (rid: string) => {
    setSelected(rid);
    setPlayerParam(rid);
    if (window.matchMedia("(max-width: 900px)").matches) setSheetOpen(true);
  };

  return (
    <>
      <TopBar />
      <div className="filters">
        <span className="filter-label">Free agents</span>
        <div className="sort-group" role="tablist" aria-label="Player type" style={{ marginLeft: 0 }}>
          {KINDS.map((k) => (
            <button
              key={k}
              role="tab"
              aria-selected={kind === k}
              className={`sort-btn${kind === k ? " active" : ""}`}
              onClick={() => setKind(k)}
            >
              {k}
            </button>
          ))}
        </div>
        {data && <span className="result-count">{items.length.toLocaleString()} players</span>}
        <span className="filter-note">
          Fair AAV = Σ mean WAR × ${data?.war_dollar_rate_m ?? 8}M ÷ years. No market inflation.
        </span>
      </div>
      <div className="main">
        <div style={{ minWidth: 0 }}>
          {error && <div className="error-box">Couldn’t load free agents: {error.message}</div>}
          {loading && <p className="dim">Loading…</p>}
          {data && (
            <table className="grid compact fa">
              <thead>
                <tr>
                  <th scope="col" className="num">#</th>
                  <th scope="col">Player</th>
                  <th scope="col" className="num" title="Mean projected fWAR">
                    {first ?? "Next"}
                  </th>
                  <th scope="col" className="num" title="Mean fWAR, next 3 seasons (p10–p90)">
                    3-yr
                  </th>
                  {SHOWN_YEARS.map((n) => (
                    <th key={n} scope="col" className="num" title={`Fair AAV for a ${n}-year deal`}>
                      {n}y AAV
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {items.map((r, i) => (
                  <tr
                    key={r.id}
                    className={`data${r.id === id ? " sel" : ""}`}
                    onClick={() => pick(r.id)}
                    tabIndex={0}
                    onKeyDown={(e) => e.key === "Enter" && pick(r.id)}
                  >
                    <td className="num dim">{i + 1}</td>
                    <td>
                      <span className="player-link">
                        <Avatar src={r.headshot_url} name={r.name} className="avatar sm" />
                        <span>
                          {r.name}
                          <span className="sub">
                            {r.position} · {fmtWar(r.age)}
                          </span>
                        </span>
                      </span>
                    </td>
                    <td className="num">{fmtWar(r.war_by_season[0] ?? 0)}</td>
                    <td className="num strong">
                      {fmtWar(r.war_3yr.mean)}
                      <span className="sub-range">
                        {fmtWar(r.war_3yr.p10, 0)}–{fmtWar(r.war_3yr.p90, 0)}
                      </span>
                    </td>
                    {SHOWN_YEARS.map((n) => {
                      const f = r.fair_contracts[n - 1];
                      return (
                        <td key={n} className="num">
                          {f ? money(f.aav_m) : "—"}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {data && !items.length && <p className="dim">No free agents in this group.</p>}
        </div>
        <DetailPanel
          id={id}
          open={sheetOpen}
          onClose={() => setSheetOpen(false)}
          extra={() => (row ? <FairContracts r={row} rate={data?.war_dollar_rate_m ?? 8} /> : null)}
        />
      </div>
      <KeyboardBar showKeys={false} />
    </>
  );
}
