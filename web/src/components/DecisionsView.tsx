"use client";

import { useEffect, useMemo, useState } from "react";
import { useDecisions } from "@/lib/hooks";
import type { DecisionRow } from "@/lib/types";
import { fmtWar } from "@/lib/format";
import { useUrlParam } from "@/lib/urlState";
import { Avatar } from "./bits";
import { DetailPanel } from "./DetailPanel";
import { TopBar } from "./TopBar";
import { KeyboardBar } from "./KeyboardBar";

const KINDS = ["all", "options", "opt_out", "arb"] as const;
const KIND_TAB: Record<(typeof KINDS)[number], string> = {
  all: "All",
  options: "Options",
  opt_out: "Opt-outs",
  arb: "Arbitration",
};
const KIND_LABEL: Record<DecisionRow["kind"], string> = {
  club_option: "Club option",
  player_option: "Player option",
  mutual_option: "Mutual option",
  vesting_option: "Vesting option",
  opt_out: "Opt-out",
  arb: "Arbitration",
};
/** Within this many $M of flipping, a call is "close". */
const CLOSE_M = 2;

const money = (n: number) => `$${fmtWar(Math.abs(n), Math.abs(n) >= 100 ? 0 : 1)}M`;
const signed = (n: number) => `${n > 0 ? "+" : n < 0 ? "−" : ""}${money(n)}`;

/** The model's call in words, and whether it favours the club (green) or not. */
function callText(r: DecisionRow): { text: string; cls: string } {
  switch (r.kind) {
    case "club_option":
    case "vesting_option":
      return r.call === "exercised"
        ? { text: "Exercise", cls: "surplus-pos" }
        : r.call === "moot"
          ? { text: "Moot", cls: "mute" }
          : { text: r.buyout_m ? "Decline, pay buyout" : "Decline", cls: "" };
    case "mutual_option":
      return r.call === "moot" ? { text: "Moot", cls: "mute" } : { text: "Declined (one side)", cls: "" };
    case "player_option":
      return r.call === "exercised"
        ? { text: "Player opts in", cls: "surplus-neg" }
        : r.call === "moot"
          ? { text: "Moot", cls: "mute" }
          : { text: "Player declines", cls: "" };
    case "opt_out":
      return r.call === "walks" ? { text: "Player opts out", cls: "" } : { text: "Player stays", cls: "surplus-neg" };
    case "arb":
      return r.call === "non-tendered"
        ? { text: "Non-tender", cls: "surplus-neg" }
        : { text: "Tender (close)", cls: "" };
  }
}

const WHO: Record<DecisionRow["kind"], string> = {
  club_option: "club",
  vesting_option: "club",
  mutual_option: "club",
  arb: "club",
  player_option: "player",
  opt_out: "player",
};

/** League-wide contract decisions: options, opt-outs and close arbitration calls, with the model's call. */
export function DecisionsView() {
  const { data, error, loading } = useDecisions();
  const [kind, setKind] = useUrlParam("kind", KINDS);
  const [season, setSeason] = useState<number | "all">("all");
  const [org, setOrg] = useState<string>("all");
  const [closeOnly, setCloseOnly] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [sheetOpen, setSheetOpen] = useState(false);
  useEffect(() => {
    const sp = new URLSearchParams(window.location.search);
    setSelected(sp.get("player"));
    if (sp.get("org")) setOrg(sp.get("org")!.toUpperCase());
  }, []);

  const all = useMemo(() => data?.items ?? [], [data]);
  const seasons = useMemo(() => [...new Set(all.map((r) => r.season))].sort((a, b) => a - b), [all]);
  const orgs = useMemo(() => [...new Set(all.map((r) => r.org).filter((o): o is string => !!o))].sort(), [all]);
  const rows = useMemo(() => {
    const xs = all.filter(
      (r) =>
        (kind === "all" ||
          (kind === "options" ? r.kind.endsWith("_option") : r.kind === kind)) &&
        (season === "all" || r.season === season) &&
        (org === "all" || r.org === org) &&
        (!closeOnly || (r.margin_m !== null && Math.abs(r.margin_m) <= CLOSE_M)) &&
        r.call !== "moot",
    );
    // Soonest first, then the closest calls.
    const gap = (r: DecisionRow) => (r.margin_m === null ? Infinity : Math.abs(r.margin_m));
    return xs.sort((a, b) => a.season - b.season || gap(a) - gap(b) || (a.id < b.id ? -1 : 1));
  }, [all, kind, season, org, closeOnly]);
  const moot = all.filter((r) => r.call === "moot").length;
  const id = selected ?? rows[0]?.id ?? null;
  const pick = (rid: string) => {
    setSelected(rid);
    const sp = new URLSearchParams(window.location.search);
    sp.set("player", rid);
    window.history.replaceState(null, "", `${window.location.pathname}?${sp.toString()}`);
    if (window.matchMedia("(max-width: 900px)").matches) setSheetOpen(true);
  };

  return (
    <>
      <TopBar />
      <div className="filters">
        <span className="filter-label">Decisions</span>
        <div className="sort-group" role="tablist" aria-label="Decision type" style={{ marginLeft: 0 }}>
          {KINDS.map((k) => (
            <button
              key={k}
              role="tab"
              aria-selected={kind === k}
              className={`sort-btn${kind === k ? " active" : ""}`}
              onClick={() => setKind(k)}
            >
              {KIND_TAB[k]}
            </button>
          ))}
        </div>
        <label>
          <span className="sr-only">Season</span>
          <select
            className="team-select"
            value={String(season)}
            onChange={(e) => setSeason(e.target.value === "all" ? "all" : Number(e.target.value))}
          >
            <option value="all">All seasons</option>
            {seasons.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </label>
        <label>
          <span className="sr-only">Club</span>
          <select className="team-select" value={org} onChange={(e) => setOrg(e.target.value)}>
            <option value="all">All clubs</option>
            {orgs.map((o) => (
              <option key={o} value={o}>
                {o}
              </option>
            ))}
          </select>
        </label>
        <label className="check">
          <input type="checkbox" checked={closeOnly} onChange={(e) => setCloseOnly(e.target.checked)} />
          Close calls only (within ${CLOSE_M}M)
        </label>
        {data && <span className="result-count">{rows.length} decisions</span>}
      </div>
      <div className="main" id="content" role="main">
        <h1 className="sr-only">Contract decisions</h1>
        <div style={{ minWidth: 0 }} className="grid-wrap">
          {error && <div className="error-box">Couldn’t load decisions: {error.message}</div>}
          {loading && !data && <p className="dim">Loading…</p>}
          {data && (
            <table className="grid compact decisions">
              <thead>
                <tr>
                  <th scope="col">Player</th>
                  <th scope="col" className="num">Season</th>
                  <th scope="col">Decision</th>
                  <th scope="col" className="num" title="Option salary (buyout below), the season's salary, or the expected arb salary">
                    Salary
                  </th>
                  <th scope="col" className="num" title={`Mean projected fWAR that season × $${data.war_dollar_rate_m}M`}>
                    Value
                  </th>
                  <th scope="col">Model&rsquo;s call</th>
                  <th scope="col" className="num" title="How far the call is from flipping, from the deciding side's view">
                    Margin
                  </th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => {
                  const c = callText(r);
                  const sel = r.id === id;
                  return (
                    <tr
                      key={`${r.id}-${r.season}-${r.kind}`}
                      className={`data${sel ? " sel" : ""}`}
                      onClick={() => pick(r.id)}
                    >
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
                              {r.position} · {r.org} · {fmtWar(r.age)}
                            </span>
                          </span>
                        </span>
                      </td>
                      <td className="num">{r.season}</td>
                      <td>{KIND_LABEL[r.kind]}</td>
                      <td className="num">
                        {r.salary_m === null ? "—" : money(r.salary_m)}
                        {r.buyout_m ? <span className="sub">{money(r.buyout_m)} buyout</span> : null}
                      </td>
                      <td className="num">
                        {r.value_m === null ? "—" : money(r.value_m)}
                        {r.war !== null && <span className="sub">{fmtWar(r.war)} WAR</span>}
                      </td>
                      <td className={c.cls}>{c.text}</td>
                      <td
                        className="num"
                        title={
                          r.margin_m === null
                            ? undefined
                            : `${WHO[r.kind] === "club" ? "Value minus salary" : "Salary minus value"}: the ${WHO[r.kind]} decides`
                        }
                      >
                        {r.margin_m === null ? "—" : signed(r.margin_m)}
                        {r.margin_m !== null && Math.abs(r.margin_m) <= CLOSE_M && <span className="sub">close</span>}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
          {data && !rows.length && <p className="dim">No decisions match these filters.</p>}
          {data && (
            <p className="note">
              Calls use each season&rsquo;s mean projected WAR at ${data.war_dollar_rate_m}M per WAR, the same rules the
              surplus numbers use: a club exercises an option when the season is worth more than the salary; a player
              opts in or stays when the salary is worth more than his projected value; mutual options are assumed
              declined (one side always wants out); a club non-tenders an arbitration player whose expected salary
              exceeds his value. Arbitration rows are next season&rsquo;s close calls only. Vesting triggers and
              incentives aren&rsquo;t modeled.
              {moot > 0 && ` ${moot} later options are hidden because control ends before them.`}
            </p>
          )}
        </div>
        <DetailPanel id={id} open={sheetOpen} onClose={() => setSheetOpen(false)} />
      </div>
      <KeyboardBar showKeys={false} />
    </>
  );
}
