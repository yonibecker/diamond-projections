"use client";

import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "next/navigation";
import { useCombo } from "@/lib/useCombo";
import { api } from "@/lib/api";
import { useMeta, usePlayer, useTrajectory } from "@/lib/hooks";
import type { PlayerDetail, RankingRow, TrajectoryResponse } from "@/lib/types";
import { CONTRACT_LABEL, ORG_NAMES } from "@/lib/labels";
import { fmtWar } from "@/lib/format";
import { extensionGain, extensionSeasons, extensionTable } from "@/lib/extension";
import { DAYS_PER_YEAR, fmtService, servicePlan, thresholds } from "@/lib/service";
import { NumberInput } from "./bits";
import { DetailPanel } from "./DetailPanel";
import { TopBar } from "./TopBar";
import { KeyboardBar } from "./KeyboardBar";

const money = (n: number) => `${n < 0 ? "−" : ""}$${fmtWar(Math.abs(n), Math.abs(n) >= 100 ? 0 : 1)}M`;
const STATUS_WORD: Record<string, string> = {
  pre_arb: "Pre-arb",
  arb: "Arbitration",
  guaranteed: "Guaranteed",
  free_agent: "Free agent",
};
const TABS = ["Extension", "Call-up timing"] as const;
type Tab = (typeof TABS)[number];
const SEASON_DAYS = 186;

function setParam(key: string, value: string) {
  const sp = new URLSearchParams(window.location.search);
  sp.set(key, value);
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
      api.rankings({ q: term, contract: ["minor_league", "pre_arb", "arb"], limit: 8 }).then(
        (r) => live && setHits(r.items),
        () => live && setHits([]),
      );
    }, 150);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [q]);
  const pick = (h: RankingRow) => {
    setParam("player", h.id);
    setQ("");
  };
  const combo = useCombo(hits.length, true, (i) => pick(hits[i]));
  return (
    <div className="trade-search filter-search">
      <label className="search wide">
        <span className="sr-only">Find a player</span>
        <input
          type="search"
          placeholder="Find a prospect or pre-arb / arb player…"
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
              <button {...combo.option(i)} onClick={() => pick(h)}>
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

const warBy = (traj: TrajectoryResponse, first: number, n: number) =>
  Array.from({ length: n }, (_, k) => traj.projected.find((x) => x.season === first + k)?.mean ?? 0);

/** First season a new deal or call-up plan can cover: the first projected one, or the next once it is underway. */
function useDecisionSeason(traj: TrajectoryResponse): number {
  const { data: meta } = useMeta();
  const first = traj.projected[0]?.season ?? 0;
  return meta?.season_progress?.season === first ? first + 1 : first;
}

/* ---------------- Extension ---------------- */

function ExtensionTab({ p, traj }: { p: PlayerDetail; traj: TrajectoryResponse }) {
  const first = useDecisionSeason(traj);
  const rate = p.surplus.war_dollar_rate_m;
  const war = useMemo(() => warBy(traj, first, 8), [traj, first]);
  const rows = useMemo(() => extensionTable(war, p.surplus.by_season ?? [], first, rate), [war, p, first, rate]);
  const controlYears = rows.findIndex((r) => r.fa_years > 0);
  const control = controlYears < 0 ? rows.length : controlYears;
  const [years, setYears] = useState(Math.min(8, Math.max(control + 2, 3)));
  const [aav, setAav] = useState<number | null>(null);
  const row = rows[years - 1];
  const seasons = useMemo(
    () => extensionSeasons(war, p.surplus.by_season ?? [], first, years, rate),
    [war, p, first, years, rate],
  );
  const offer = aav ?? Math.round(row.break_even_aav_m * 0.85 * 10) / 10;
  const gain = extensionGain(row, offer);
  const club = p.org ? (ORG_NAMES[p.org] ?? p.org) : "his club";
  const firstName = p.name.split(" ")[0];
  const controlRow = rows[Math.max(0, control - 1)];
  const maxBar = Math.max(offer, ...seasons.map((s) => s.cost_m ?? s.value_m), 1);

  return (
    <>
      <section className="trade-team ext-summary">
        <p>
          <strong>{p.name}</strong> is under {club} control for{" "}
          <strong>
            {control} more season{control === 1 ? "" : "s"}
          </strong>
          {control > 0 && (
            <>
              {" "}
              ({first}–{first + control - 1}), when {club} expect to pay him{" "}
              <strong>{money(controlRow.status_quo_cost_m)}</strong> in total for{" "}
              <strong>{fmtWar(controlRow.war)} WAR</strong>
            </>
          )}
          . After that he can be a free agent.
        </p>
        <p className="dim">
          An extension trades those cheap control years plus some free-agent years for one guaranteed salary. The{" "}
          <strong>break-even AAV</strong> is the yearly salary at which {club} expect to come out exactly even compared
          with going year to year. Deals usually land below it, because {firstName} gives up some expected pay for
          guaranteed money.
        </p>
      </section>

      <section className="trade-team">
        <div className="trade-team-head">
          <span className="section-title">
            1 · Pick a length
          </span>
          <span className="dim">
            click a row
          </span>
        </div>
        <table className="grid compact">
          <thead>
            <tr>
              <th scope="col" className="num">Years</th>
              <th scope="col">Covers</th>
              <th scope="col">Buys out</th>
              <th scope="col" className="num" title="Sum of mean projected fWAR over the deal">WAR</th>
              <th scope="col" className="num" title="Salary per year at which the club comes out even">Break-even AAV</th>
              <th scope="col" className="num">Total</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr
                key={r.years}
                className={`data${r.years === years ? " sel" : ""}`}
                onClick={() => {
                  setYears(r.years);
                  setAav(null);
                }}
              >
                <td className="num strong">
                  <button
                    type="button"
                    className="row-btn"
                    aria-pressed={r.years === years}
                    aria-label={`${r.years}-year deal`}
                    onClick={(e) => {
                      e.stopPropagation();
                      setYears(r.years);
                      setAav(null);
                    }}
                  >
                    {r.years}
                  </button>
                </td>
                <td className="dim">
                  {first}–{first + r.years - 1}
                </td>
                <td className="dim">
                  {r.fa_years ? `${r.fa_years} free-agent yr${r.fa_years > 1 ? "s" : ""}` : "control years only"}
                </td>
                <td className="num">{fmtWar(r.war)}</td>
                <td className="num strong">{money(r.break_even_aav_m)}</td>
                <td className="num">{money(r.break_even_aav_m * r.years)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="trade-team">
        <div className="trade-team-head">
          <span className="section-title">
            2 · What a {years}-year deal covers
          </span>
          <span className="legend-inline">
            <i className="sw nodeal" /> without a deal <i className="sw ext" /> your offer
          </span>
        </div>
        <table className="grid compact ext-seasons">
          <thead>
            <tr>
              <th scope="col">Season</th>
              <th scope="col">Without a deal</th>
              <th scope="col" className="num">WAR</th>
              <th
                scope="col"
                className="num"
                title="Expected salary without a deal; for free-agent years, his market value"
              >
                Pay
              </th>
              <th scope="col" style={{ width: "34%" }}>
                <span className="sr-only">Bars</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {seasons.map((s) => {
              const pay = s.cost_m ?? s.value_m;
              return (
                <tr key={s.season}>
                  <td className="strong">{s.season}</td>
                  <td className={s.status === "free_agent" ? "surplus-neg" : "dim"}>
                    {STATUS_WORD[s.status]}
                    {s.status === "free_agent" && <span className="sub">market price</span>}
                  </td>
                  <td className="num">{fmtWar(s.war)}</td>
                  <td className="num">{money(pay)}</td>
                  <td>
                    <div className="bar-pair">
                      <i className="nodeal" style={{ width: `${(Math.max(pay, 0) / maxBar) * 100}%` }} />
                      <i className="ext" style={{ width: `${(offer / maxBar) * 100}%` }} />
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>

      <section className="trade-team">
        <div className="trade-team-head">
          <span className="section-title">
            3 · Try an offer
          </span>
        </div>
        <div className="ext-form">
          <label>
            Years
            <NumberInput
              min={1}
              max={8}
              step={1}
              value={years}
              onValue={(n) => {
                setYears(Math.round(n));
                setAav(null);
              }}
            />
          </label>
          <label>
            Salary per year ($M)
            <NumberInput min={0} step={0.5} value={offer} onValue={setAav} />
          </label>
        </div>
        <p className="ext-verdict">
          {years} years at {money(offer)} a year is <strong>{money(offer * years)}</strong> guaranteed
          {row.break_even_aav_m > 0 && (
            <>
              ,{" "}
              <strong>
                {Math.round(Math.abs(1 - offer / row.break_even_aav_m) * 100)}%{" "}
                {offer <= row.break_even_aav_m ? "below" : "above"}
              </strong>{" "}
              break-even
            </>
          )}
          .{" "}
          {gain >= 0 ? (
            <>
              {club} expect to come out <strong className="surplus-pos">{money(gain)} ahead</strong>; {firstName} gives
              up {money(gain)} of expected pay in exchange for the guarantee.
            </>
          ) : (
            <>
              {club} expect to <strong className="surplus-neg">overpay by {money(-gain)}</strong>; {firstName} expects{" "}
              {money(-gain)} more than he would earn without a deal.
            </>
          )}
        </p>
        <p className="note">
          Expected values from the projections ($8M per WAR). The offer starts 15% below break-even as an example.
        </p>
      </section>
    </>
  );
}

/* ---------------- Call-up timing ---------------- */

function CallupTab({ p, traj }: { p: PlayerDetail; traj: TrajectoryResponse }) {
  const first = useDecisionSeason(traj);
  const startDays = Math.round((p.service_time?.decimal ?? 0) * DAYS_PER_YEAR);
  const [day, setDay] = useState(0);
  const plan = useMemo(() => servicePlan(first, day, SEASON_DAYS, startDays), [first, day, startDays]);
  const base = useMemo(() => servicePlan(first, 0, SEASON_DAYS, startDays), [first, startDays]);
  const t = thresholds(SEASON_DAYS);
  const war = useMemo(() => warBy(traj, first, 12), [traj, first]);
  const extra = plan.fa_season > base.fa_season ? plan.fa_season - 1 : null;
  const missed = war[0] * Math.min(1, day / SEASON_DAYS);
  const week = (d: number) => `week ${Math.floor(d / 7) + 1}`;

  return (
    <>
      <section className="trade-team ext-summary">
        <p>
          When {p.name} is called up decides how long his club controls him. A full service year is{" "}
          <strong>172 days</strong>, and a regular season runs about {SEASON_DAYS} days. Arriving after the first{" "}
          {t.fullYearBy} days of {first} delays free agency a year. Arriving after day {t.fullYearBy} but within the
          first {t.superTwoBy} days likely makes him <strong>Super Two</strong> (a fourth, pricier arbitration year).
        </p>
        <p className="dim">
          Service so far: {p.service_time?.display ?? "0.000"}. Assumes he stays up once called up and that {first} has
          a standard-length season.
        </p>
      </section>
      <section className="trade-team">
        <div className="trade-team-head">
          <span className="section-title">
            Call-up: day {day} of {first} ({week(day)})
          </span>
          <span className="dim">
            {plan.super_two ? "Super Two" : "not Super Two"} · free agent {plan.fa_season}
          </span>
        </div>
        <input
          className="range"
          type="range"
          min={0}
          max={SEASON_DAYS}
          value={day}
          onChange={(e) => setDay(Number(e.target.value))}
          aria-label="Call-up day"
        />
        <div className="range-marks">
          <span>Opening day</span>
          <span style={{ left: `${(t.fullYearBy / SEASON_DAYS) * 100}%` }}>day {t.fullYearBy}: extra year</span>
          <span style={{ left: `${(t.superTwoBy / SEASON_DAYS) * 100}%` }}>day {t.superTwoBy}: past Super Two</span>
        </div>
        <dl className="d-facts ext-facts" style={{ marginTop: 16 }}>
          <dt>Club control</dt>
          <dd>
            {plan.control_seasons} seasons ({first}–{plan.fa_season - 1}), free agent {plan.fa_season}
          </dd>
          <dt>Extra season vs opening day</dt>
          <dd className={extra ? "surplus-pos" : undefined}>
            {extra ? `${extra}: ${fmtWar(war[extra - first] ?? 0)} projected WAR` : "none"}
          </dd>
          <dt>WAR missed in {first}</dt>
          <dd>
            {fmtWar(missed)} (share of a {fmtWar(war[0])}-WAR season)
          </dd>
          <dt>Arbitration years</dt>
          <dd>
            {plan.seasons
              .filter((s) => s.status === "arb")
              .map((s) => s.season)
              .join(", ") || "—"}
          </dd>
        </dl>
      </section>
      <section className="trade-team">
        <div className="trade-team-head">
          <span className="section-title">
            Season by season
          </span>
        </div>
        <table className="grid compact">
          <thead>
            <tr>
              <th scope="col">Season</th>
              <th scope="col">Status</th>
              <th scope="col" className="num">Days</th>
              <th scope="col" className="num">Service after</th>
              <th scope="col" className="num">Proj. WAR</th>
            </tr>
          </thead>
          <tbody>
            {plan.seasons.map((s) => (
              <tr key={s.season}>
                <td className="strong">{s.season}</td>
                <td className={s.status === "free_agent" ? "surplus-neg" : "dim"}>{STATUS_WORD[s.status]}</td>
                <td className="num">{s.status === "free_agent" ? "—" : s.days}</td>
                <td className="num">{s.status === "free_agent" ? "—" : fmtService(s.service_end)}</td>
                <td className="num">{fmtWar(war[s.season - first] ?? 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  );
}

/** Contracts: extensions and call-up timing for one player, with the player panel on the right. */
export function ExtensionView() {
  const sp = useSearchParams();
  const id = sp.get("player");
  const tab: Tab = sp.get("tab") === "callup" ? "Call-up timing" : "Extension";
  const player = usePlayer(id);
  const traj = useTrajectory(id);
  const p = player.data;
  const [sheetOpen, setSheetOpen] = useState(false);
  const controlled = p && (p.contract_status === "pre_arb" || p.contract_status === "arb");
  const callable = p && (p.contract_status === "minor_league" || (p.service_time?.decimal ?? 0) < 1);

  return (
    <>
      <TopBar />
      <div className="filters">
        <span className="filter-label">Contracts</span>
        <PlayerSearch />
        <div className="sort-group" role="group" aria-label="Tool" style={{ marginLeft: 0 }}>
          {TABS.map((x) => (
            <button
              key={x}
              aria-pressed={tab === x}
              className={`sort-btn${tab === x ? " active" : ""}`}
              onClick={() => setParam("tab", x === "Extension" ? "extension" : "callup")}
            >
              {x}
            </button>
          ))}
        </div>
      </div>
      <div className="main" id="content" role="main">
        <h1 className="sr-only">Contracts</h1>
        <div style={{ minWidth: 0 }} className="trade-builder">
          {player.error && <div className="error-box">Couldn’t load player: {player.error.message}</div>}
          {!id && (
            <section className="trade-team">
              <p className="dim trade-empty">
                Search for a player above, or open one from a Rankings panel. Extensions work for pre-arb and
                arbitration players; call-up timing for prospects without a full year of service.
              </p>
            </section>
          )}
          {p &&
            traj.data &&
            tab === "Extension" &&
            (controlled ? (
              <ExtensionTab key={p.id} p={p} traj={traj.data} />
            ) : (
              <div className="error-box">
                {p.name} is {CONTRACT_LABEL[p.contract_status].toLowerCase()}, so there are no control years to buy
                out.{callable ? " Try Call-up timing." : ""}
              </div>
            ))}
          {p &&
            traj.data &&
            tab === "Call-up timing" &&
            (callable ? (
              <CallupTab key={p.id} p={p} traj={traj.data} />
            ) : (
              <div className="error-box">
                {p.name} already has {p.service_time.display} of service, so the call-up clock no longer applies.
              </div>
            ))}
          {p && !traj.data && <p className="dim">Loading projections…</p>}
        </div>
        <DetailPanel id={id} open={sheetOpen} onClose={() => setSheetOpen(false)} />
      </div>
      <KeyboardBar showKeys={false} />
    </>
  );
}
