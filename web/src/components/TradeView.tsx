"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "next/navigation";
import { api } from "@/lib/api";
import { useResource } from "@/lib/hooks";
import type { PlayerDetail, RankingRow } from "@/lib/types";
import { CONTRACT_LABEL } from "@/lib/labels";
import { fmtMoney, fmtWar } from "@/lib/format";
import { Avatar, OrgLabel } from "./bits";
import { TopBar } from "./TopBar";
import { KeyboardBar } from "./KeyboardBar";

type Side = "a" | "b";
const SIDES: Side[] = ["a", "b"];
const MAX_PER_SIDE = 12;

const ids = (v: string | null) => (v ?? "").split(",").filter(Boolean).slice(0, MAX_PER_SIDE);

function writeUrl(next: Record<Side, string[]>) {
  const sp = new URLSearchParams(window.location.search);
  for (const s of SIDES) {
    if (next[s].length) sp.set(s, next[s].join(","));
    else sp.delete(s);
  }
  const qs = sp.toString().replace(/%2C/gi, ",");
  window.history.replaceState(null, "", `${window.location.pathname}${qs ? `?${qs}` : ""}`);
}

interface Totals {
  roc: number;
  war3: number;
  surplus: number;
  guaranteed: number;
}

function totals(ps: PlayerDetail[]): Totals {
  return ps.reduce(
    (t, p) => ({
      roc: t.roc + p.roc_war.mean,
      war3: t.war3 + p.war_3yr.mean,
      surplus: t.surplus + p.surplus_m.mean,
      guaranteed: t.guaranteed + (p.contract?.guaranteed_remaining_m ?? 0),
    }),
    { roc: 0, war3: 0, surplus: 0, guaranteed: 0 },
  );
}

function Search({ onAdd, exclude }: { onAdd: (r: RankingRow) => void; exclude: Set<string> }) {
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
      api.rankings({ q: term, limit: 8 }).then(
        (r) => live && setHits(r.items),
        () => live && setHits([]),
      );
    }, 150);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [q]);
  const shown = hits.filter((h) => !exclude.has(h.id));
  return (
    <div className="trade-search">
      <label className="search wide">
        <span className="sr-only">Add a player</span>
        <input
          type="search"
          placeholder="Add a player…"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          autoComplete="off"
          spellCheck={false}
          onKeyDown={(e) => {
            if (e.key === "Enter" && shown[0]) {
              onAdd(shown[0]);
              setQ("");
            }
          }}
        />
      </label>
      {shown.length > 0 && (
        <ul className="trade-hits" role="listbox">
          {shown.map((h) => (
            <li key={h.id}>
              <button
                role="option"
                aria-selected={false}
                onClick={() => {
                  onAdd(h);
                  setQ("");
                }}
              >
                <span>{h.name}</span>
                <span className="dim">
                  {h.position} · {h.org ?? "FA"} · {fmtWar(h.age)}
                </span>
                <span className="mono">{fmtMoney(h.surplus_m.mean)}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function SideCard({
  side,
  players,
  loading,
  onAdd,
  onRemove,
  exclude,
}: {
  side: Side;
  players: PlayerDetail[];
  loading: boolean;
  onAdd: (r: RankingRow) => void;
  onRemove: (id: string) => void;
  exclude: Set<string>;
}) {
  const t = totals(players);
  return (
    <section className="trade-side">
      <h2 className="section-title">
        Side {side.toUpperCase()} receives <span className="aside">{players.length} players</span>
      </h2>
      <Search onAdd={onAdd} exclude={exclude} />
      {loading && !players.length && <p className="dim">Loading…</p>}
      {players.length > 0 && (
        <table className="grid trade">
          <thead>
            <tr>
              <th scope="col">Player</th>
              <th scope="col" title="Contract status · first free-agent season">Contract</th>
              <th scope="col" className="num" title="Mean fWAR, next 3 seasons">3-yr</th>
              <th scope="col" className="num" title="Mean rest-of-career fWAR (p10–p90)">RoC</th>
              <th scope="col" className="num" title="Mean surplus value, $M (p10–p90)">Surplus</th>
              <th scope="col"><span className="sr-only">Remove</span></th>
            </tr>
          </thead>
          <tbody>
            {players.map((p) => (
              <tr key={p.id}>
                <td>
                  <Link href={`/?player=${p.id}`} className="player-link">
                    <Avatar src={p.headshot_url} name={p.name} className="avatar sm" />
                    <span>
                      {p.name}
                      <span className="sub">
                        {p.position} · <OrgLabel org={p.org} logo={p.org_logo_url} /> · {fmtWar(p.age)}
                      </span>
                    </span>
                  </Link>
                </td>
                <td className="dim">
                  {CONTRACT_LABEL[p.contract_status]}
                  {p.contract?.fa_eligible_season ? <span className="sub">FA {p.contract.fa_eligible_season}</span> : null}
                </td>
                <td className="num">{fmtWar(p.war_3yr.mean)}</td>
                <td className="num">
                  {fmtWar(p.roc_war.mean)}
                  <span className="sub-range">
                    {fmtWar(p.roc_war.p10, 0)}–{fmtWar(p.roc_war.p90, 0)}
                  </span>
                </td>
                <td className={`num ${p.surplus_m.mean >= 0 ? "surplus-pos" : "surplus-neg"}`}>
                  {fmtMoney(p.surplus_m.mean)}
                  <span className="sub-range">
                    {fmtMoney(p.surplus_m.p10)} to {fmtMoney(p.surplus_m.p90)}
                  </span>
                </td>
                <td>
                  <button className="icon-btn" aria-label={`Remove ${p.name}`} onClick={() => onRemove(p.id)}>
                    ×
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr>
              <th scope="row">Total</th>
              <td className="dim">{t.guaranteed > 0 ? `$${Math.round(t.guaranteed)}M guaranteed` : ""}</td>
              <td className="num">{fmtWar(t.war3)}</td>
              <td className="num">{fmtWar(t.roc)}</td>
              <td className={`num ${t.surplus >= 0 ? "surplus-pos" : "surplus-neg"}`}>{fmtMoney(t.surplus)}</td>
              <td />
            </tr>
          </tfoot>
        </table>
      )}
    </section>
  );
}

/** Trade evaluator: what each side receives, valued with the same projections as the rankings. */
export function TradeView() {
  const sp = useSearchParams();
  const sel = useMemo<Record<Side, string[]>>(() => ({ a: ids(sp.get("a")), b: ids(sp.get("b")) }), [sp]);
  const all = [...sel.a, ...sel.b];
  const key = all.length ? `trade:${[...all].sort().join(",")}` : null;
  const { data, loading, error } = useResource(key, () => Promise.all(all.map((id) => api.player(id))));
  const byId = useMemo(() => new Map((data ?? []).map((p) => [p.id, p])), [data]);
  const players = (s: Side) => sel[s].map((id) => byId.get(id)).filter((p): p is PlayerDetail => !!p);
  const exclude = new Set(all);

  const update = (s: Side, next: string[]) => writeUrl({ ...sel, [s]: next });
  const ta = totals(players("a"));
  const tb = totals(players("b"));
  const net = { surplus: ta.surplus - tb.surplus, war3: ta.war3 - tb.war3, roc: ta.roc - tb.roc };
  const ready = sel.a.length > 0 && sel.b.length > 0 && !!data;

  return (
    <>
      <TopBar />
      <main className="page">
        <header className="page-head">
          <h1>Trade evaluator</h1>
          <p className="lede">
            Add the players each side receives. Totals add each player&rsquo;s expected value (the mean of his simulated
            careers); the p10&ndash;p90 ranges are per player and are not summed. Surplus counts only seasons the
            receiving club controls, at $8M per WAR.
          </p>
        </header>
        {error && <div className="error-box">Couldn’t load players: {error.message}</div>}
        {ready && (
          <div className="trade-verdict" aria-live="polite">
            {Math.abs(net.surplus) < 0.5 ? (
              <strong>Even on surplus value.</strong>
            ) : (
              <strong>
                Side {net.surplus > 0 ? "A" : "B"} gains {fmtMoney(Math.abs(net.surplus)).replace(/^[+−]/, "")} in
                surplus value.
              </strong>
            )}
            <span className="dim">
              Next 3 years: Side {net.war3 >= 0 ? "A" : "B"} +{fmtWar(Math.abs(net.war3))} WAR · Rest of career: Side{" "}
              {net.roc >= 0 ? "A" : "B"} +{fmtWar(Math.abs(net.roc))} WAR
            </span>
          </div>
        )}
        <div className="trade-cols">
          {SIDES.map((s) => (
            <SideCard
              key={s}
              side={s}
              players={players(s)}
              loading={loading}
              exclude={exclude}
              onAdd={(r) => update(s, [...sel[s], r.id].slice(0, MAX_PER_SIDE))}
              onRemove={(id) => update(s, sel[s].filter((x) => x !== id))}
            />
          ))}
        </div>
      </main>
      <KeyboardBar showKeys={false} />
    </>
  );
}
