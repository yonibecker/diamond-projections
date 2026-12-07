"use client";

import { useEffect, useState } from "react";
import { useAvailable, useSignals } from "@/lib/hooks";
import type { AvailableRow, SignalRow } from "@/lib/types";
import { CONTRACT_LABEL } from "@/lib/labels";
import { fmtDate, fmtMoney, fmtWar } from "@/lib/format";
import { Avatar } from "./bits";
import { DetailPanel } from "./DetailPanel";
import { TopBar } from "./TopBar";
import { KeyboardBar } from "./KeyboardBar";

const TABS = [
  { key: "buy", label: "Buy low" },
  { key: "sell", label: "Sell high" },
  { key: "waivers", label: "Waiver watch" },
] as const;
type TabKey = (typeof TABS)[number]["key"];
const KIND_LABEL: Record<AvailableRow["availability"]["kind"], string> = {
  designated: "Designated",
  released: "Released",
  elected_fa: "Elected FA",
};
const NOTES: Record<TabKey, string> = {
  buy: "Regulars projected well above last season: down years the model expects to bounce back.",
  sell: "Regulars projected well below last season: career years the model expects to fade.",
  waivers: "Designated for assignment or released in the last 30 days, and not claimed, outrighted or signed since.",
};

function setParams(patch: Record<string, string>) {
  const sp = new URLSearchParams(window.location.search);
  for (const [k, v] of Object.entries(patch)) sp.set(k, v);
  window.history.replaceState(null, "", `${window.location.pathname}?${sp.toString()}`);
}

function PlayerCell({ r }: { r: { name: string; headshot_url: string | null; position: string; age: number; org: string | null } }) {
  return (
    <span className="player-link">
      <Avatar src={r.headshot_url} name={r.name} className="avatar sm" />
      <span>
        {r.name}
        <span className="sub">
          {r.position} · {r.org ?? "FA"} · {fmtWar(r.age)}
        </span>
      </span>
    </span>
  );
}

function SignalTable({ rows, last, next, sel, pick }: { rows: SignalRow[]; last: number; next: number; sel: string | null; pick: (id: string) => void }) {
  return (
    <table className="grid compact">
      <thead>
        <tr>
          <th scope="col" className="num">#</th>
          <th scope="col">Player</th>
          <th scope="col" className="num" title={`fWAR in ${last}`}>{last}</th>
          <th scope="col" className="num" title={`Mean projected fWAR in ${next}`}>{next}</th>
          <th scope="col" className="num" title="Projection minus last season">Gap</th>
          <th scope="col" className="num" title="Mean fWAR, next 3 seasons">3-yr</th>
          <th scope="col" className="num" title="Mean surplus value, $M">Surplus</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r, i) => (
          <tr key={r.id} className={`data${r.id === sel ? " sel" : ""}`} onClick={() => pick(r.id)} tabIndex={0} onKeyDown={(e) => e.key === "Enter" && pick(r.id)}>
            <td className="num dim">{i + 1}</td>
            <td><PlayerCell r={r} /></td>
            <td className="num">{fmtWar(r.last_war)}</td>
            <td className="num">{fmtWar(r.next_war)}</td>
            <td className={`num strong ${r.delta >= 0 ? "surplus-pos" : "surplus-neg"}`}>
              {r.delta >= 0 ? "+" : "−"}
              {fmtWar(Math.abs(r.delta))}
            </td>
            <td className="num">{fmtWar(r.war_3yr.mean)}</td>
            <td className={`num ${r.surplus_m.mean >= 0 ? "surplus-pos" : "surplus-neg"}`}>{fmtMoney(r.surplus_m.mean)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function WaiverTable({ rows, sel, pick }: { rows: AvailableRow[]; sel: string | null; pick: (id: string) => void }) {
  return (
    <table className="grid compact">
      <thead>
        <tr>
          <th scope="col">Player</th>
          <th scope="col">Move</th>
          <th scope="col" className="num">Date</th>
          <th scope="col" className="num" title="Mean fWAR, next 3 seasons">3-yr</th>
          <th scope="col" className="num" title="Mean rest-of-career fWAR">RoC</th>
          <th scope="col">Status</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.id} className={`data${r.id === sel ? " sel" : ""}`} onClick={() => pick(r.id)} tabIndex={0} onKeyDown={(e) => e.key === "Enter" && pick(r.id)}>
            <td><PlayerCell r={{ ...r, org: r.availability.from_org ?? r.org }} /></td>
            <td className={r.availability.kind === "designated" ? "surplus-neg" : "dim"} title={r.availability.description}>
              {KIND_LABEL[r.availability.kind]}
            </td>
            <td className="num dim"><time dateTime={r.availability.date}>{fmtDate(r.availability.date, { month: "short", day: "numeric" })}</time></td>
            <td className="num strong">{fmtWar(r.war_3yr.mean)}</td>
            <td className="num">{fmtWar(r.roc_war.mean)}</td>
            <td className="dim">{CONTRACT_LABEL[r.contract_status]}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Market: buy-low / sell-high lists and the waiver / DFA watch, in the Rankings layout. */
export function MarketView() {
  const signals = useSignals();
  const avail = useAvailable();
  const [tab, setTab] = useState<TabKey>("buy");
  const [selected, setSelected] = useState<string | null>(null);
  const [sheetOpen, setSheetOpen] = useState(false);
  // Free-agency elections are the regular FA class (see Free agents); hide them by default.
  const [withElections, setWithElections] = useState(false);
  useEffect(() => {
    const sp = new URLSearchParams(window.location.search);
    const t = sp.get("tab");
    if (t === "sell" || t === "waivers" || t === "buy") setTab(t);
    setSelected(sp.get("player"));
  }, []);
  const s = signals.data;
  const waivers = (avail.data?.items ?? []).filter((r) => withElections || r.availability.kind !== "elected_fa");
  const rows = tab === "buy" ? s?.buy_low : tab === "sell" ? s?.sell_high : avail.data ? waivers : undefined;
  const id = selected ?? rows?.[0]?.id ?? null;
  const pick = (rid: string) => {
    setSelected(rid);
    setParams({ player: rid });
    if (window.matchMedia("(max-width: 900px)").matches) setSheetOpen(true);
  };
  const err = signals.error ?? avail.error;

  return (
    <>
      <TopBar />
      <div className="filters">
        <span className="filter-label">Market</span>
        <div className="sort-group" role="tablist" aria-label="List" style={{ marginLeft: 0 }}>
          {TABS.map((t) => (
            <button
              key={t.key}
              role="tab"
              aria-selected={tab === t.key}
              className={`sort-btn${tab === t.key ? " active" : ""}`}
              onClick={() => {
                setTab(t.key);
                setSelected(null);
                setParams({ tab: t.key });
              }}
            >
              {t.label}
            </button>
          ))}
        </div>
        {rows && <span className="result-count">{rows.length} players</span>}
        {tab === "waivers" && (
          <label className="check">
            <input type="checkbox" checked={withElections} onChange={(e) => setWithElections(e.target.checked)} />
            Include free-agency elections
          </label>
        )}
        <span className="filter-note">{NOTES[tab]}</span>
      </div>
      <div className="main" id="content" role="main">
        <h1 className="sr-only">Market</h1>
        <div style={{ minWidth: 0 }}>
          {err && <div className="error-box">Couldn’t load: {err.message}</div>}
          {!rows && !err && <p className="dim">Loading…</p>}
          {s && s.last_season && s.next_season && tab !== "waivers" && rows && (
            <SignalTable rows={rows as SignalRow[]} last={s.last_season} next={s.next_season} sel={id} pick={pick} />
          )}
          {tab === "waivers" && avail.data && <WaiverTable rows={waivers} sel={id} pick={pick} />}
          {rows && !rows.length && <p className="dim">Nobody on this list right now.</p>}
          {tab !== "waivers" && (
            <p className="note">
              Some gap is normal: projections regress toward a player&rsquo;s history, so big seasons project lower and
              bad ones higher. Players with 300+ PA or 60+ IP last season, on a club.
            </p>
          )}
        </div>
        <DetailPanel id={id} open={sheetOpen} onClose={() => setSheetOpen(false)} />
      </div>
      <KeyboardBar showKeys={false} />
    </>
  );
}
