"use client";

import Link from "next/link";
import { useRef } from "react";
import { useMedia, useModal } from "@/lib/useModal";
import type { HistoryResponse, PlayerDetail, SeasonToDate } from "@/lib/types";
import { useComps, useHistory, useMeta, usePlayer, useTrajectory } from "@/lib/hooks";
import { playerCard, slug } from "@/lib/shareCard";
import { ShareImage } from "./ShareImage";
import { fmtDate, fmtEra, fmtMoney, fmtOptions, fmtQOs, fmtWar } from "@/lib/format";
import { CONTRACT_LABEL } from "@/lib/labels";
import { Avatar, OrgLabel, StatusChip } from "./bits";
import { TrajectoryChart } from "./TrajectoryChart";

interface Props {
  id: string | null;
  open: boolean;
  onClose(): void;
  inCompare?: boolean;
  compareFull?: boolean;
  /** Omit to hide the Compare button (pages without a compare tray). */
  onToggleCompare?(id: string): void;
  /** Extra content shown under the header metrics (e.g. fair contracts). */
  extra?: (p: PlayerDetail) => React.ReactNode;
}

/** Deferred money: FG's note, plus the present value surplus uses. */
export function Deferrals({ p }: { p: PlayerDetail }) {
  const c = p.contract;
  return (
    <>
      <dt>Deferred</dt>
      <dd title="Surplus counts deferred deals at present value (the luxury-tax valuation), not the cash total.">
        {c.deferrals}
        {c.guaranteed_remaining_pv_m != null && ` · remaining ${fmtMoney(c.guaranteed_remaining_pv_m)} in present value`}
      </dd>
    </>
  );
}

function contractLine(p: PlayerDetail): string {
  const c = p.contract;
  if (c.status === "guaranteed" && c.guaranteed_through)
    return `$${fmtWar(c.guaranteed_remaining_m, 0)}M thru ${c.guaranteed_through}${c.aav_m ? ` · $${fmtWar(c.aav_m)}M AAV` : ""}`;
  if (c.status === "free_agent") return "Unsigned";
  return `${CONTRACT_LABEL[c.status]}${c.fa_eligible_season ? ` · FA ${c.fa_eligible_season}` : ""}`;
}

/** Both models' own projections, for prospects with MLB time. */
export function ModelViews({ p }: { p: PlayerDetail }) {
  const v = p.model_views!;
  const rows = [
    { label: "Prospect model", view: v.prospect, weight: 1 - p.mlb_model_weight },
    { label: "MLB model", view: v.mlb, weight: p.mlb_model_weight },
  ];
  return (
    <>
      {rows.map(({ label, view, weight }) => (
        <div key={label} style={{ display: "contents" }}>
          <dt>{label}</dt>
          <dd
            title="This model's own projection before weighting. The blend moves fully to the MLB model after a short call-up; on past call-ups that tracked realized WAR better."
          >
            RoC {fmtWar(view.roc_war.mean)} ({fmtWar(view.roc_war.p10, 0)}–{fmtWar(view.roc_war.p90, 0)})
            {" · "}3-yr {fmtWar(view.war_3yr.mean)}
            {" · "}weight {Math.round(weight * 100)}%
          </dd>
        </div>
      ))}
    </>
  );
}

/** Hitting and pitching projections for two-way players. */
export function SideViews({ p }: { p: PlayerDetail }) {
  const v = p.two_way_sides!;
  const rows = [
    { label: "Hitting", view: v.hitting },
    { label: "Pitching", view: v.pitching },
  ];
  return (
    <>
      {rows.map(({ label, view }) => (
        <div key={label} style={{ display: "contents" }}>
          <dt>{label}</dt>
          <dd title="Each side projected by its own MLB comp model. The headline numbers add the two sides season by season.">
            RoC {fmtWar(view.roc_war.mean)} ({fmtWar(view.roc_war.p10, 0)}–{fmtWar(view.roc_war.p90, 0)})
            {" · "}3-yr {fmtWar(view.war_3yr.mean)}
          </dd>
        </div>
      ))}
    </>
  );
}

export function MetricTiles({ p }: { p: PlayerDetail }) {
  return (
    <div className="d-metrics">
      <div className="d-metric">
        <div className="k">RoC fWAR</div>
        <div className="v">{fmtWar(p.roc_war.mean)}</div>
        <div className="b">
          {fmtWar(p.roc_war.p10, 0)}–{fmtWar(p.roc_war.p90, 0)} p10/90
        </div>
      </div>
      <div className="d-metric">
        <div className="k">Next 3 yr</div>
        <div className="v">{fmtWar(p.war_3yr.mean)}</div>
        <div className="b">
          {fmtWar(p.war_3yr.p10)}–{fmtWar(p.war_3yr.p90)}
        </div>
      </div>
      <div className="d-metric">
        <div className="k">Surplus</div>
        <div className={`v ${p.surplus_m.mean >= 0 ? "surplus-pos" : "surplus-neg"}`}>{fmtMoney(p.surplus_m.mean)}</div>
        <div className="b" title={`${fmtMoney(p.surplus_m.p10)} to ${fmtMoney(p.surplus_m.p90)}, p10/p90`}>
          @ ${p.surplus.war_dollar_rate_m}M/WAR
        </div>
      </div>
    </div>
  );
}

/** ".371 wOBA in 212 PA, expected .342 · +0.7 WAR/yr" */
export function seasonToDate(s: SeasonToDate): string {
  const rate = (x: number) => (s.stat === "wOBA" ? x.toFixed(3).replace(/^0/, "") : x.toFixed(2));
  const vol = s.stat === "wOBA" ? `${Math.round(s.volume)} PA` : `${fmtWar(s.volume)} IP`;
  return `${rate(s.observed)} ${s.stat} in ${vol}, expected ${rate(s.expected)} · ${signed(s.war_shift)} WAR/yr`;
}

const signed = (n: number) => `${n > 0 ? "+" : n < 0 ? "−" : ""}${fmtWar(Math.abs(n))}`;

/** How the headline numbers moved across snapshots (newest first), with what changed. */
export function History({ h }: { h: HistoryResponse }) {
  const pts = h.points;
  if (pts.length <= 1) {
    return pts.length ? (
      <div className="foot-note">Tracked since {fmtDate(pts[0].as_of_date)}; no change since.</div>
    ) : null;
  }
  const rows = pts
    .map((pt, i) => {
      const prev = i > 0 ? pts[i - 1] : null;
      const why = [
        prev && prev.model_version !== pt.model_version ? `model ${pt.model_version}` : null,
        prev && prev.org !== pt.org ? `→ ${pt.org ?? "FA"}` : null,
        prev && prev.contract_status !== pt.contract_status ? CONTRACT_LABEL[pt.contract_status] : null,
      ].filter(Boolean);
      return { pt, prev, why: why.join(" · ") || (prev ? "new data" : "first tracked") };
    })
    .reverse()
    .slice(0, 6);
  return (
    <table className="history">
      <thead>
        <tr>
          <th scope="col">Date</th>
          <th scope="col" className="num">RoC</th>
          <th scope="col" className="num">3-yr</th>
          <th scope="col" className="num">Surplus</th>
          <th scope="col" className="num">Rank</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(({ pt, prev, why }) => (
          <tr key={pt.as_of_date + pt.model_version} title={why}>
            <td>
              {fmtDate(pt.as_of_date)}
              <span className="sub">{why}</span>
            </td>
            <td className="num">
              {fmtWar(pt.roc_war)}
              {prev && <span className="sub">{signed(pt.roc_war - prev.roc_war)}</span>}
            </td>
            <td className="num">
              {fmtWar(pt.war_3yr)}
              {prev && <span className="sub">{signed(pt.war_3yr - prev.war_3yr)}</span>}
            </td>
            <td className="num">
              {fmtMoney(pt.surplus_m)}
              {prev && <span className="sub">{fmtMoney(pt.surplus_m - prev.surplus_m)}</span>}
            </td>
            <td className="num">#{pt.ranks.roc_war}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Skeleton() {
  return (
    <div aria-busy="true">
      <div className="d-head">
        <div className="d-avatar skeleton" />
        <div style={{ flex: 1 }}>
          <div className="skeleton" style={{ height: 22, width: "70%", marginBottom: 8 }} />
          <div className="skeleton" style={{ height: 12, width: "50%" }} />
        </div>
      </div>
      <div className="skeleton" style={{ height: 70, margin: "16px 0" }} />
      <div className="skeleton" style={{ height: 180 }} />
    </div>
  );
}

export function DetailPanel({ id, open, onClose, inCompare = false, compareFull = false, onToggleCompare, extra }: Props) {
  const player = usePlayer(id);
  const traj = useTrajectory(id);
  const comps = useComps(id, 10);
  const hist = useHistory(id);
  const { data: meta } = useMeta();
  // Below 900px an opened panel is a bottom sheet: treat it as a dialog.
  const narrow = useMedia("(max-width: 900px)");
  const sheet = open && narrow;
  const box = useRef<HTMLElement>(null);
  const closeBtn = useRef<HTMLButtonElement>(null);
  useModal(sheet, onClose, box, closeBtn);
  // While the next player loads, keep the previous one on screen (dimmed)
  // rather than flashing the skeleton on every row change.
  const last = useRef<PlayerDetail | undefined>(undefined);
  if (player.data) last.current = player.data;
  const switching = !!id && !player.data && !player.error && !!last.current;
  const p = player.data ?? (switching ? last.current : undefined);
  // The sections below belong to the new id: hold them until its player loads.
  const trajData = switching ? undefined : traj.data;
  const compsData = switching ? undefined : comps.data;
  const histData = switching ? undefined : hist.data;

  return (
    <>
      {open && <div className="sheet-backdrop" onClick={onClose} aria-hidden="true" />}
      <aside
        ref={box}
        className={`detail${open ? " open" : ""}`}
        aria-label="Player detail"
        role={sheet ? "dialog" : undefined}
        aria-modal={sheet || undefined}
      >
        <div className="close-sheet">
          <button className="btn" onClick={onClose} ref={closeBtn}>
            Close
          </button>
        </div>
        {!id && <div className="empty">Select a player.</div>}
        {id && player.error && <div className="error-box">Couldn’t load player: {player.error.message}</div>}
        {id && !p && !player.error && <Skeleton />}
        {p && (
          <div className={switching ? "stale" : undefined}>
            <div className="d-head">
              <Avatar src={p.headshot_url} name={p.name} className="d-avatar" />
              <div style={{ minWidth: 0 }}>
                <h2>{p.name}</h2>
                <div className="d-sub">
                  {p.position}
                  <span className="sep">·</span>
                  <OrgLabel org={p.org} logo={p.org_logo_url} />
                  {p.level !== "MLB" && (
                    <>
                      <span className="sep">·</span>
                      {p.level}
                    </>
                  )}
                  <span className="sep">·</span>
                  age {fmtWar(p.age)}
                  <span className="sep">·</span>
                  <StatusChip status={p.status} />
                </div>
              </div>
            </div>
            <dl className="d-facts">
              <dt>Ranks</dt>
              <dd>
                #{p.ranks.roc_war} RoC · #{p.ranks.war_3yr} 3-yr · #{p.ranks.surplus} surplus
              </dd>
              <dt>Service</dt>
              <dd>
                {p.service_time.display}
                {p.debut_season ? ` · debut ${p.debut_season}` : ""}
                {p.career_war ? ` · ${fmtWar(p.career_war)} career fWAR` : ""}
              </dd>
              <dt>Contract</dt>
              <dd>{contractLine(p)}</dd>
              {p.contract.deferrals && <Deferrals p={p} />}
              {p.contract.incentives && (
                <>
                  <dt>Incentives</dt>
                  <dd title="As listed on the payroll page; surplus doesn't count incentives.">{p.contract.incentives}</dd>
                </>
              )}
              {p.latest_move && (
                <>
                  <dt>Latest move</dt>
                  <dd title="From MLB's transactions feed. A move newer than the saved contract data also updates the org and contract status.">
                    <time dateTime={p.latest_move.date}>{fmtDate(p.latest_move.date)}</time>: {p.latest_move.description}
                  </dd>
                </>
              )}
              {p.qo_history && p.qo_history.length > 0 && (
                <>
                  <dt>Qualifying offer</dt>
                  <dd title="A player can receive the qualifying offer once in his career (since 2017). From MLB.com's yearly QO decisions.">
                    {fmtQOs(p.qo_history)}
                  </dd>
                </>
              )}
              {/* A free agent is trivially off every 40-man roster. */}
              {p.options && p.contract_status !== "free_agent" && (
                <>
                  <dt>40-man</dt>
                  <dd title="Option years: a season with 20+ days on optional assignment (MLB transactions since 2010). A fourth option year isn't modeled.">
                    {fmtOptions(p.options)}
                  </dd>
                </>
              )}
              {p.season_to_date && (
                <>
                  <dt>{p.season_to_date.season} so far</dt>
                  <dd title="His line this season against what his last three seasons implied (regressed). The gap moves every projected season, by an amount fit on past seasons that grows with playing time.">
                    {seasonToDate(p.season_to_date)}
                  </dd>
                </>
              )}
              {p.p_war2 != null && (
                <>
                  <dt>2+ WAR career</dt>
                  <dd title="Share of this player's simulated careers that reach 2 fWAR, calibrated on past prospects.">
                    {Math.round(p.p_war2 * 100)}% chance
                  </dd>
                </>
              )}
              {p.contract.options.length > 0 && (
                <>
                  <dt>Options</dt>
                  <dd>{p.contract.options.join("; ")}</dd>
                </>
              )}
              <dt>Model</dt>
              <dd>
                {p.model_source === "blend"
                  ? `blend · ${Math.round(p.mlb_model_weight * 100)}% MLB comps`
                  : p.model_source === "mlb"
                    ? "MLB comp model"
                    : "prospect comp model"}
              </dd>
              {p.model_views && <ModelViews p={p} />}
              {p.two_way_sides && <SideViews p={p} />}
            </dl>

            <MetricTiles p={p} />
            <div className="foot-note" style={{ marginTop: -8 }}>
              Surplus thru {p.surplus.horizon_through}: {fmtWar(p.surplus.horizon_war.mean)} WAR × $
              {p.surplus.war_dollar_rate_m}M − ${fmtWar(p.surplus.cost_m, 0)}M cost. Range {fmtMoney(p.surplus_m.p10)} to{" "}
              {fmtMoney(p.surplus_m.p90)}.
              {meta?.season_progress && (
                <>
                  {" "}
                  Totals count the {Math.round(meta.season_progress.remaining * 100)}% of {meta.season_progress.season} still to
                  play; the chart shows {meta.season_progress.season} at a full-season pace.
                </>
              )}
            </div>
            {extra?.(p)}

            <div className="section-title">
              WAR trajectory <span className="aside">past · projected · p10–p90</span>
            </div>
            {trajData ? (
              <TrajectoryChart series={[{ trajectory: trajData, color: "var(--accent)", label: p.name }]} />
            ) : (
              <div className="skeleton" style={{ height: 180 }} />
            )}
            <div className="legend">
              <span>
                <i style={{ background: "var(--fg-dim)" }} />
                actual
              </span>
              <span>
                <i style={{ background: "var(--accent)" }} />
                mean
              </span>
              <span>
                <i className="band-sw" style={{ background: "var(--accent)" }} />
                p10–p90
              </span>
            </div>

            {histData && histData.points.length > 0 && (
              <>
                <div className="section-title">
                  Projection history <span className="aside">means · when they moved</span>
                </div>
                <History h={histData} />
              </>
            )}

            <div className="section-title">
              Top comps{" "}
              <span className="aside">
                kNN · {compsData?.comps.length ?? "…"} of {compsData?.k ?? 30}
              </span>
            </div>
            {compsData ? (
              <ul className="comps">
                {compsData.comps.map((c, i) => (
                  <li key={`${c.comp_id}-${c.match_season}`} title={`Matched at age ${c.match_age} (${c.match_season}); weight ${(c.weight * 100).toFixed(1)}%`}>
                    <span className="cr">{i + 1}</span>
                    <span className="cn">
                      {c.name}
                      <span className="era">{fmtEra(c.debut_season, c.final_season)}</span>
                    </span>
                    <span className="cw">
                      {fmtWar(c.outcome_war)} WAR
                      {c.outcome_censored && (
                        <span className="cens" title="Still active: outcome is a lower bound">
                          +
                        </span>
                      )}
                    </span>
                    <span className="cs">{Math.round(c.similarity * 100)}%</span>
                  </li>
                ))}
              </ul>
            ) : (
              <div className="skeleton" style={{ height: 200 }} />
            )}
            <div className="foot-note">Outcome = fWAR after the matched age. + = still active (lower bound).</div>

            <div className="detail-actions">
              {!switching && meta && (
                <ShareImage
                  filename={`${slug(p.name)}-projection.png`}
                  render={() =>
                    playerCard(p, traj.data, {
                      asOf: meta.as_of_date,
                      modelVersion: meta.model_version.replace(/-fixture$/, ""),
                    })
                  }
                />
              )}
              {(p.contract_status === "pre_arb" || p.contract_status === "arb") && (
                <Link className="btn" href={`/extension?player=${p.id}`}>
                  Extension calculator
                </Link>
              )}
              {onToggleCompare && (
                <button
                  className={`btn${inCompare ? " primary" : ""}`}
                  onClick={() => onToggleCompare(p.id)}
                  disabled={!inCompare && compareFull}
                >
                  {inCompare ? "✓ In compare" : "+ Compare"} <kbd>C</kbd>
                </button>
              )}
            </div>
          </div>
        )}
      </aside>
    </>
  );
}
