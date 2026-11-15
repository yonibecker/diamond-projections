"use client";

import type { PlayerDetail } from "@/lib/types";
import { useComps, usePlayer, useTrajectory } from "@/lib/hooks";
import { fmtEra, fmtMoney, fmtWar } from "@/lib/format";
import { CONTRACT_LABEL } from "@/lib/labels";
import { Avatar, OrgLabel, StatusChip } from "./bits";
import { TrajectoryChart } from "./TrajectoryChart";

interface Props {
  id: string | null;
  open: boolean;
  onClose(): void;
  inCompare: boolean;
  compareFull: boolean;
  onToggleCompare(id: string): void;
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

export function DetailPanel({ id, open, onClose, inCompare, compareFull, onToggleCompare }: Props) {
  const player = usePlayer(id);
  const traj = useTrajectory(id);
  const comps = useComps(id, 10);
  const p = player.data;

  return (
    <>
      {open && <div className="sheet-backdrop" onClick={onClose} aria-hidden="true" />}
      <aside className={`detail${open ? " open" : ""}`} aria-label="Player detail" aria-live="polite">
        <div className="close-sheet">
          <button className="btn" onClick={onClose}>
            Close
          </button>
        </div>
        {!id && <div className="empty">Select a player.</div>}
        {id && player.error && <div className="error-box">Couldn’t load player: {player.error.message}</div>}
        {id && !p && !player.error && <Skeleton />}
        {p && (
          <>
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
              {p.latest_move && (
                <>
                  <dt>Latest move</dt>
                  <dd title="From MLB's transactions feed. A move newer than the saved contract data also updates the org and contract status.">
                    {p.latest_move.date}: {p.latest_move.description}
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
            </div>

            <div className="section-title">
              WAR trajectory <span className="aside">past · projected · p10–p90</span>
            </div>
            {traj.data ? (
              <TrajectoryChart series={[{ trajectory: traj.data, color: "var(--accent)", label: p.name }]} />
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

            <div className="section-title">
              Top comps{" "}
              <span className="aside">
                kNN · {comps.data?.comps.length ?? "…"} of {comps.data?.k ?? 30}
              </span>
            </div>
            {comps.data ? (
              <ul className="comps">
                {comps.data.comps.map((c, i) => (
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
              <button
                className={`btn${inCompare ? " primary" : ""}`}
                onClick={() => onToggleCompare(p.id)}
                disabled={!inCompare && compareFull}
              >
                {inCompare ? "✓ In compare" : "+ Compare"} <kbd>C</kbd>
              </button>
            </div>
          </>
        )}
      </aside>
    </>
  );
}
