"use client";

import { useEffect, useRef } from "react";
import { api } from "@/lib/api";
import { useResource } from "@/lib/hooks";
import type { Band, PlayerDetail } from "@/lib/types";
import { fmtEra, fmtMoney, fmtWar } from "@/lib/format";
import { CONTRACT_LABEL } from "@/lib/labels";
import { OrgLabel, SERIES, StatusChip } from "./bits";
import { TrajectoryChart } from "./TrajectoryChart";

interface Props {
  ids: string[];
  onRemove(id: string): void;
  onClose(): void;
}

type Metric = { label: string; get(p: PlayerDetail): Band; money?: boolean };
const METRICS: Metric[] = [
  { label: "RoC fWAR", get: (p) => p.roc_war },
  { label: "Next 3 yr", get: (p) => p.war_3yr },
  { label: "Surplus", get: (p) => p.surplus_m, money: true },
];

export function ComparePanel({ ids, onRemove, onClose }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const res = useResource(ids.length ? `cmp:${ids.join(",")}` : null, () =>
    Promise.all(ids.map((id) => Promise.all([api.player(id), api.trajectory(id), api.comps(id, 5)]))),
  );

  useEffect(() => {
    const prev = document.activeElement as HTMLElement | null;
    ref.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        onClose();
      }
    };
    document.addEventListener("keydown", onKey, true);
    return () => {
      document.removeEventListener("keydown", onKey, true);
      prev?.focus?.();
    };
  }, [onClose]);

  const data = res.data;
  const best = (m: Metric) => (data ? Math.max(...data.map(([p]) => m.get(p).mean)) : null);

  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="sheet" role="dialog" aria-modal="true" aria-label="Compare players" tabIndex={-1} ref={ref}>
        <div className="sheet-head">
          <h2>Compare</h2>
          <button className="btn" onClick={onClose}>
            Close <kbd>Esc</kbd>
          </button>
        </div>
        {res.error && <div className="error-box">{res.error.message}</div>}
        {!data && !res.error && <div className="skeleton" style={{ height: 320 }} />}
        {data && (
          <>
            <TrajectoryChart
              height={240}
              band={false}
              series={data.map(([p, t], i) => ({ trajectory: t, color: SERIES[i], label: p.name }))}
            />
            <div className="legend" style={{ marginBottom: 14 }}>
              {data.map(([p], i) => (
                <span key={p.id}>
                  <i style={{ background: SERIES[i] }} />
                  {p.name}
                </span>
              ))}
              <span className="mute">dots = actual · line = projected mean</span>
            </div>
            <div className="cmp-grid" style={{ gridTemplateColumns: `repeat(auto-fit, minmax(220px, 1fr))` }}>
              {data.map(([p, , c], i) => (
                <div className="cmp-col" key={p.id}>
                  <h3>
                    <i style={{ background: SERIES[i] }} />
                    {p.name}
                  </h3>
                  <div className="d-sub" style={{ marginBottom: 8 }}>
                    {p.position}
                    <span className="sep">·</span>
                    <OrgLabel org={p.org} logo={p.org_logo_url} />
                    <span className="sep">·</span>
                    {fmtWar(p.age)}
                    <span className="sep">·</span>
                    <StatusChip status={p.status} />
                  </div>
                  {METRICS.map((m) => {
                    const b = m.get(p);
                    const isBest = data.length > 1 && b.mean === best(m);
                    return (
                      <div className="cmp-row" key={m.label}>
                        <span className="k">{m.label}</span>
                        <span className={`v${isBest ? " best" : ""}`}>
                          {m.money ? fmtMoney(b.mean) : fmtWar(b.mean)}
                          <small>
                            {m.money ? `${fmtMoney(b.p10)} – ${fmtMoney(b.p90)}` : `${fmtWar(b.p10)} – ${fmtWar(b.p90)}`}
                          </small>
                        </span>
                      </div>
                    );
                  })}
                  <div className="cmp-row">
                    <span className="k">Service</span>
                    <span className="mono">{p.service_time.display}</span>
                  </div>
                  <div className="cmp-row">
                    <span className="k">Contract</span>
                    <span style={{ fontSize: 12, textAlign: "right" }}>
                      {CONTRACT_LABEL[p.contract_status]}
                      {p.contract.guaranteed_through ? ` thru ${p.contract.guaranteed_through}` : ""}
                    </span>
                  </div>
                  <div className="section-title" style={{ marginTop: 12 }}>
                    Top comps
                  </div>
                  <ul className="comps">
                    {c.comps.map((cp, j) => (
                      <li key={`${cp.comp_id}-${cp.match_season}`}>
                        <span className="cr">{j + 1}</span>
                        <span className="cn">
                          {cp.name}
                          <span className="era">{fmtEra(cp.debut_season, cp.final_season)}</span>
                        </span>
                        <span className="cw">{fmtWar(cp.outcome_war)}</span>
                        <span className="cs">{Math.round(cp.similarity * 100)}%</span>
                      </li>
                    ))}
                  </ul>
                  <button className="btn" style={{ marginTop: 10 }} onClick={() => onRemove(p.id)}>
                    Remove
                  </button>
                </div>
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
