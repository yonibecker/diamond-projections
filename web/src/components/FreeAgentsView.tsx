"use client";

import { useUrlParam } from "@/lib/urlState";
import { useEffect, useMemo, useState } from "react";
import { useFreeAgents } from "@/lib/hooks";
import type { FreeAgentRow, MarketModel } from "@/lib/types";
import { fmtMoney, fmtQOs, fmtWar } from "@/lib/format";
import { Avatar, NumberInput } from "./bits";
import { DetailPanel } from "./DetailPanel";
import { TopBar } from "./TopBar";
import { KeyboardBar } from "./KeyboardBar";

const money = (n: number) => `$${fmtWar(n, n >= 100 ? 0 : 1)}M`;
const KINDS = ["All", "Hitters", "Starters", "Relievers"] as const;
const SHOWN_YEARS = [1, 3, 5];
const VIEWS = ["board", "qo"] as const;

function setPlayerParam(id: string) {
  const sp = new URLSearchParams(window.location.search);
  sp.set("player", id);
  window.history.replaceState(null, "", `${window.location.pathname}?${sp.toString()}`);
}

/** Fair contract by length, shown in the detail panel for the selected free agent. */
function FairContracts({ r, rate, model }: { r: FreeAgentRow; rate: number; model: MarketModel | null }) {
  const mkt = r.market?.aav_m ?? null;
  // Longest deal whose fair AAV still covers the market price.
  const covered = mkt == null ? 0 : r.fair_contracts.filter((f) => f.aav_m >= mkt).length;
  return (
    <>
      {mkt != null && model && (
        <>
          <div className="section-title">
            Market price <span className="aside">recent free-agent deals</span>
          </div>
          <p className="note" style={{ marginTop: 0 }}>
            Free agents with his recent WAR ({fmtWar(r.market!.wwar)} weighted over three seasons) have signed for about{" "}
            <strong>{money(mkt)}</strong> a year.{" "}
            {covered === 0
              ? "His projection doesn’t cover that price at any length."
              : covered === r.fair_contracts.length
                ? `His projection covers that price for every length up to ${covered} years.`
                : `His projection covers that price for deals of up to ${covered} year${covered === 1 ? "" : "s"}.`}
          </p>
        </>
      )}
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
            {mkt != null && (
              <th scope="col" className="num" title="Fair AAV minus the market AAV: below zero, the market pays more than the projection is worth">
                vs market
              </th>
            )}
          </tr>
        </thead>
        <tbody>
          {r.fair_contracts.map((f) => (
            <tr key={f.years}>
              <td>{f.years}</td>
              <td className="num">{fmtWar(f.war)}</td>
              <td className="num">{money(f.aav_m)}</td>
              <td className="num">{money(f.aav_m * f.years)}</td>
              {mkt != null && (
                <td className={`num ${f.aav_m >= mkt ? "surplus-pos" : "surplus-neg"}`}>{fmtMoney(f.aav_m - mkt)}</td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
      {model && (
        <div className="foot-note">
          Market AAV = ${model.intercept_m}M + ${model.per_war_m}M × weighted WAR, fit to {model.n_deals} free-agent
          deals starting {model.first_seasons[0]}-{model.first_seasons[1]} that still run into 2027 (deferred money at
          present value). Shorter deals that already ended aren&rsquo;t in the data, and there&rsquo;s no estimate
          below {model.min_wwar} weighted WAR.
        </div>
      )}
    </>
  );
}

const QO_DEFAULT_M = 22.0;

function qoCall(value: number, qo: number): { label: string; cls: string } {
  if (value >= qo) return { label: "Offer", cls: "surplus-pos" };
  if (value >= 0.85 * qo) return { label: "Borderline", cls: "" };
  return { label: "Don't offer", cls: "surplus-neg" };
}

/** Qualifying-offer screen: one projected season's value vs the QO salary. */
function QOTable({
  rows,
  qo,
  rate,
  first,
  sel,
  pick,
}: {
  rows: FreeAgentRow[];
  qo: number;
  rate: number;
  first: number | null | undefined;
  sel: string | null;
  pick: (id: string) => void;
}) {
  return (
    <table className="grid compact fa">
      <thead>
        <tr>
          <th scope="col">Player</th>
          <th scope="col">Left</th>
          <th scope="col" className="num" title="Mean projected fWAR next season">{first ?? "Next"} WAR</th>
          <th scope="col" className="num" title="That WAR at the flat $/WAR">1-yr value</th>
          <th scope="col" className="num" title="Value minus the QO salary">vs QO</th>
          <th scope="col">Call</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => {
          const w = r.war_by_season[0] ?? 0;
          const v = Math.max(w, 0) * rate;
          const c = qoCall(v, qo);
          return (
            <tr key={r.id} className={`data${r.id === sel ? " sel" : ""}`} onClick={() => pick(r.id)}>
              <td>
                <span className="player-link">
                  <Avatar src={r.headshot_url} name={r.name} className="avatar sm" />
                  <span>
                    <button
                      type="button"
                      className="row-btn"
                      onClick={(e) => {
                        e.stopPropagation();
                        pick(r.id);
                      }}
                    >
                      {r.name}
                    </button>
                    <span className="sub">
                      {r.position} · {fmtWar(r.age)}
                    </span>
                  </span>
                </span>
              </td>
              <td className="dim">{r.last_org}</td>
              <td className="num">{fmtWar(w)}</td>
              <td className="num">{money(v)}</td>
              <td className={`num ${v - qo >= 0 ? "surplus-pos" : "surplus-neg"}`}>
                {v - qo >= 0 ? "+" : "−"}
                {money(Math.abs(v - qo))}
              </td>
              <td className={c.cls}>{c.label}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

/** This offseason's MLB free agents, in the Rankings layout: compact table + detail panel. */
export function FreeAgentsView() {
  const { data, error, loading } = useFreeAgents();
  const [kind, setKind] = useUrlParam<(typeof KINDS)[number]>("type", KINDS);
  const [view, setView] = useUrlParam("view", VIEWS);
  const [qo, setQo] = useState(QO_DEFAULT_M);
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
  const qoRows = useMemo(
    () =>
      items
        .filter((r) => r.qo_eligible && r.last_org)
        .sort((a, b) => (b.war_by_season[0] ?? 0) - (a.war_by_season[0] ?? 0) || (a.id < b.id ? -1 : 1))
        .slice(0, 60),
    [items],
  );
  // Free agents who already received a QO (ineligible for another), best first.
  const hadQO = useMemo(
    () =>
      items
        .filter((r) => (r.qo_history?.length ?? 0) > 0)
        .sort((a, b) => (b.war_by_season[0] ?? 0) - (a.war_by_season[0] ?? 0) || (a.id < b.id ? -1 : 1))
        .slice(0, 12),
    [items],
  );
  const id = selected ?? (view === "qo" ? qoRows[0]?.id : items[0]?.id) ?? null;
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
        <div className="sort-group" role="tablist" aria-label="View" style={{ marginLeft: 0 }}>
          {(
            [
              ["board", "Board"],
              ["qo", "Qualifying offers"],
            ] as const
          ).map(([v, label]) => (
            <button
              key={v}
              role="tab"
              aria-selected={view === v}
              className={`sort-btn${view === v ? " active" : ""}`}
              onClick={() => {
                setView(v);
                setSelected(null);
              }}
            >
              {label}
            </button>
          ))}
        </div>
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
        {data && (
          <span className="result-count">{(view === "qo" ? qoRows.length : items.length).toLocaleString()} players</span>
        )}
        {view === "qo" ? (
          <label className="qo-input">
            QO $M
            <NumberInput step={0.1} min={0} value={qo} onValue={setQo} />
          </label>
        ) : (
          <span className="filter-note">
            Fair AAV = Σ mean WAR × ${data?.war_dollar_rate_m ?? 8}M ÷ years. Market = what similar free agents
            signed for.
          </span>
        )}
      </div>
      <div className="main" id="content" role="main">
        <h1 className="sr-only">Free agents</h1>
        <div style={{ minWidth: 0 }} className="grid-wrap">
          {error && <div className="error-box">Couldn’t load free agents: {error.message}</div>}
          {loading && <p className="dim">Loading…</p>}
          {data && view === "qo" && (
            <>
              <QOTable rows={qoRows} qo={qo} rate={data.war_dollar_rate_m} first={first} sel={id} pick={pick} />
              <p className="note">
                Free agents who spent all of last season with one club, best first. A club offers when one projected
                season is worth at least the QO salary, so an acceptance is still a fair one-year deal; a decline
                returns draft-pick compensation (not valued here). Set the QO amount for this offseason above.
                Players who already received a QO (this offseason included) can&rsquo;t get another and are left out.
              </p>
              {hadQO.length > 0 && (
                <p className="note">
                  Already received a QO:{" "}
                  {hadQO.map((r, i) => (
                    <span key={r.id}>
                      {i > 0 && " · "}
                      <button type="button" className="link-btn" onClick={() => pick(r.id)}>
                        {r.name}
                      </button>{" "}
                      <span className="dim">({fmtQOs(r.qo_history!.slice(-1))})</span>
                    </span>
                  ))}
                </p>
              )}
            </>
          )}
          {data && view === "board" && (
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
                  <th scope="col" className="num" title="Estimated market AAV, from recent free-agent deals">
                    Market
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
                    <td className="num">{r.market ? money(r.market.aav_m) : "—"}</td>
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
          {data && view === "board" && !items.length && <p className="dim">No free agents in this group.</p>}
        </div>
        <DetailPanel
          id={id}
          open={sheetOpen}
          onClose={() => setSheetOpen(false)}
          extra={() =>
            row ? (
              <FairContracts r={row} rate={data?.war_dollar_rate_m ?? 8} model={data?.market_model ?? null} />
            ) : null
          }
        />
      </div>
      <KeyboardBar showKeys={false} />
    </>
  );
}
