"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect } from "react";
import type { BattingLine, PitchingLine, PlayerDetail, SeasonValue, TrajectoryResponse } from "@/lib/types";
import { useComps, useHistory, useMeta, usePlayer, usePlayerStats, useTrajectory } from "@/lib/hooks";
import { ApiRequestError } from "@/lib/api";
import { fmtDate, fmtMoney, fmtWar } from "@/lib/format";
import { playerCard, slug } from "@/lib/shareCard";
import { Avatar, OrgLabel, StatusChip } from "./bits";
import { CompsList, History, MetricTiles, PlayerFacts, SurplusNote } from "./DetailPanel";
import { KeyboardBar } from "./KeyboardBar";
import { ShareImage } from "./ShareImage";
import { TopBar } from "./TopBar";
import { TrajectoryChart } from "./TrajectoryChart";

/** ".302", or a dash. */
const rate = (x: number | null) => (x == null ? "–" : x.toFixed(3).replace(/^0/, ""));
const num = (x: number | null | undefined, d = 0) => (x == null ? "–" : x.toFixed(d));
const pct = (x: number | null) => (x == null ? "–" : `${(x * 100).toFixed(1)}%`);
const dollars = (x: number) => `${x < 0 ? "−" : ""}$${Math.abs(x).toFixed(1)}M`;

type Col<T> = [label: string, title: string, cell: (r: T) => React.ReactNode];

const BATTING: Col<BattingLine>[] = [
  ["PA", "Plate appearances", (r) => r.pa],
  ["AVG", "Batting average", (r) => rate(r.avg)],
  ["OBP", "On-base percentage (sacrifice flies not in our data, so slightly off the official figure)", (r) => rate(r.obp)],
  ["SLG", "Slugging percentage", (r) => rate(r.slg)],
  ["HR", "Home runs", (r) => num(r.hr)],
  ["SB", "Stolen bases", (r) => num(r.sb)],
  ["BB%", "Walks per plate appearance", (r) => pct(r.bb_pct)],
  ["K%", "Strikeouts per plate appearance", (r) => pct(r.k_pct)],
  ["wRC+", "MLB only. 100 = league average (FanGraphs)", (r) => num(r.wrc_plus)],
  ["MLB eq.", "Minors only: his wOBA translated to MLB. About .315 is an average MLB hitter", (r) => rate(r.mlb_eq)],
  ["fWAR", "MLB only (FanGraphs)", (r) => num(r.war, 1)],
];

const PITCHING: Col<PitchingLine>[] = [
  ["G", "Games", (r) => r.g],
  ["GS", "Games started", (r) => r.gs],
  ["IP", "Innings (.1 and .2 are thirds)", (r) => r.ip.toFixed(1)],
  ["ERA", "Earned run average", (r) => num(r.era, 2)],
  ["WHIP", "Walks and hits per inning", (r) => num(r.whip, 2)],
  ["K/9", "Strikeouts per nine innings", (r) => num(r.k9, 1)],
  ["BB/9", "Walks per nine innings", (r) => num(r.bb9, 1)],
  ["HR/9", "Home runs per nine innings", (r) => num(r.hr9, 1)],
  ["FIP", "Fielding-independent pitching", (r) => num(r.fip, 2)],
  ["MLB eq.", "Minors only: his FIP translated to MLB. Lower is better", (r) => num(r.mlb_eq, 2)],
  ["fWAR", "MLB only (FanGraphs)", (r) => num(r.war, 1)],
];

export function StatsTable<T extends BattingLine | PitchingLine>({ lines, cols }: { lines: T[]; cols: Col<T>[] }) {
  return (
    <div className="grid-wrap" tabIndex={0} role="region" aria-label="Career stats">
      <table className="grid stats">
        <thead>
          <tr>
            <th scope="col">Season</th>
            <th scope="col">Level</th>
            <th scope="col">Team</th>
            <th scope="col" className="num">Age</th>
            {cols.map(([label, title]) => (
              <th key={label} scope="col" className="num" title={title}>{label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {lines.map((r) => (
            <tr key={`${r.year}-${r.level}`} className={r.level === "MLB" ? "mlb" : undefined}>
              <td className="yr">{r.year}</td>
              <td>{r.level}</td>
              <td className="dim team-cell" title={r.teams.join(", ")}>{r.teams.join(", ") || "–"}</td>
              <td className="num">{r.age ?? "–"}</td>
              {cols.map(([label, , cell]) => (
                <td key={label} className="num">{cell(r)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const DECISION: Record<string, string> = {
  guaranteed: "Guaranteed",
  exercised: "Option picked up",
  declined: "Option declined",
  "non-tendered": "Non-tendered",
  "opted-out": "Opts out",
  stays: "Stays",
};
const STATUS: Record<string, string> = { pre_arb: "Pre-arb", arb: "Arbitration", guaranteed: "Guaranteed" };

/** Year by year: WAR, range, chance he plays, and what the contract makes of it. */
function Outlook({ p, t, underway }: { p: PlayerDetail; t: TrajectoryResponse; underway: number | null }) {
  const money = new Map<number, SeasonValue>((p.surplus.by_season ?? []).map((b) => [b.season, b]));
  return (
    <div className="grid-wrap" tabIndex={0} role="region" aria-label="Projection by season">
      <table className="grid">
        <thead>
          <tr>
            <th scope="col">Season</th>
            <th scope="col" className="num">Age</th>
            <th scope="col" className="num" title="Mean projected fWAR">WAR</th>
            <th scope="col" className="num" title="1 in 10 chance of finishing below the first number, 1 in 10 above the second">p10–p90</th>
            <th scope="col" className="num" title="Chance he plays in MLB that season">Plays</th>
            {money.size > 0 && (
              <>
                <th scope="col">Contract</th>
                <th scope="col" className="num" title="Expected salary">Salary</th>
                <th scope="col" className="num" title="WAR × $/WAR − salary">Surplus</th>
              </>
            )}
          </tr>
        </thead>
        <tbody>
          {t.projected.map((s) => {
            const b = money.get(s.season);
            const gone = b && ["non-tendered", "declined", "opted-out"].includes(b.decision);
            return (
              <tr key={s.season}>
                <td className="yr">{s.season}{s.season === underway && <span className="sub">full-season pace</span>}</td>
                <td className="num">{s.age}</td>
                <td className="num strong">{fmtWar(s.mean)}</td>
                <td className="num">{fmtWar(s.p10)} to {fmtWar(s.p90)}</td>
                <td className="num">{Math.round(s.p_active * 100)}%</td>
                {money.size > 0 && (
                  <>
                <td className="dim">{b ? (DECISION[b.decision] ?? STATUS[b.status] ?? b.status) : "–"}</td>
                <td className="num">{b && !gone ? dollars(b.full_cost_m ?? b.cost_m) : "–"}</td>
                <td className={`num ${b && !gone ? (b.surplus_m >= 0 ? "surplus-pos" : "surplus-neg") : ""}`}>
                  {b && !gone ? fmtMoney(b.surplus_m) : "–"}
                </td>
                  </>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const HANDS = { L: "Left", R: "Right", S: "Switch" } as const;

function Bio({ p }: { p: PlayerDetail }) {
  const rows: [string, React.ReactNode][] = [
    ["Born", p.birth_date ? fmtDate(p.birth_date) : null],
    ["Bats / throws", p.bats || p.throws ? `${p.bats ? HANDS[p.bats] : "–"} / ${p.throws ? HANDS[p.throws] : "–"}` : null],
    [
      "Size",
      p.height_in ? `${Math.floor(p.height_in / 12)}′${p.height_in % 12}″${p.weight_lb ? ` · ${p.weight_lb} lb` : ""}` : null,
    ],
    [
      "Signed",
      p.draft
        ? `${p.draft.year} draft${p.draft.round ? `, round ${p.draft.round}` : ""}${p.draft.pick ? ` (#${p.draft.pick})` : ""}`
        : p.international
          ? "International amateur"
          : null,
    ],
  ];
  return (
    <dl className="d-facts">
      {rows.map(([k, v]) => v && (
        <div key={k} style={{ display: "contents" }}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function PlayerView() {
  const params = useParams<{ id: string }>();
  const id = params?.id ? decodeURIComponent(params.id) : null;
  const { data: p, error } = usePlayer(id);
  const { data: t } = useTrajectory(id);
  const { data: comps } = useComps(id, 30);
  const { data: hist } = useHistory(id);
  const stats = usePlayerStats(id);
  const { data: meta } = useMeta();
  const name = p?.name;
  useEffect(() => {
    if (name) document.title = `${name} · Diamond Projections`;
  }, [name]);

  const s = stats.data;
  const missing = error instanceof ApiRequestError && error.status === 404;
  const both = !!s && s.batting.length > 0 && s.pitching.length > 0;
  // His own side first (a two-way player hits first).
  const sides = s && ([
    { key: "Batting", el: s.batting.length > 0 && <StatsTable lines={s.batting} cols={BATTING} /> },
    { key: "Pitching", el: s.pitching.length > 0 && <StatsTable lines={s.pitching} cols={PITCHING} /> },
  ].filter((x) => x.el));
  if (sides && p?.player_type === "pitcher" && p.position !== "TWP") sides.reverse();

  return (
    <>
      <TopBar />
      <main className="page" id="content">
        <p className="crumb">
          <Link href={id ? `/?player=${encodeURIComponent(id)}` : "/"}>Rankings</Link> / {name ?? "Player"}
        </p>
        {error && (
          <>
            <h1 className="sr-only">Player</h1>
            <div className="error-box">
              {missing ? "This player isn’t in the current rankings." : `Couldn’t load this player: ${error.message}`}
            </div>
          </>
        )}
        {!p && !error && <div className="skeleton" style={{ height: 320 }} aria-busy="true" />}
        {p && (
          <>
            <header className="team-head player-head">
              <Avatar src={p.headshot_url} name={p.name} className="d-avatar" />
              <div className="who">
                <h1>{p.name}</h1>
                <p className="d-sub">
                  {p.position}
                  <span className="sep">·</span>
                  {p.org ? (
                    <Link href={`/teams/${p.org}`}><OrgLabel org={p.org} logo={p.org_logo_url} /></Link>
                  ) : (
                    <OrgLabel org={p.org} logo={p.org_logo_url} />
                  )}
                  {p.level !== "MLB" && <><span className="sep">·</span>{p.level}</>}
                  <span className="sep">·</span>
                  age {fmtWar(p.age)}
                  <span className="sep">·</span>
                  <StatusChip status={p.status} />
                </p>
              </div>
              <div className="detail-actions">
                {(p.contract_status === "pre_arb" || p.contract_status === "arb") && (
                  <Link className="btn" href={`/extension?player=${p.id}`}>Extension calculator</Link>
                )}
                {meta && (
                  <ShareImage
                    filename={`${slug(p.name)}-projection.png`}
                    render={() =>
                      playerCard(p, t, { asOf: meta.as_of_date, modelVersion: meta.model_version.replace(/-fixture$/, "") })
                    }
                  />
                )}
              </div>
            </header>
            <MetricTiles p={p} />
            <SurplusNote p={p} />

            <section>
              <h2 className="section-title">
                Career stats <span className="aside">by season and level</span>
              </h2>
              {stats.error && <div className="error-box">Couldn’t load stats: {stats.error.message}</div>}
              {!s && !stats.error && <div className="skeleton" style={{ height: 160 }} />}
              {sides?.map((x) => (
                <div key={x.key}>
                  {both && <h3 className="group-title">{x.key}</h3>}
                  {x.el}
                </div>
              ))}
              {sides?.length === 0 && <p className="dim">No professional stats on file.</p>}
            </section>

            <div className="team-cols player-cols">
              <div>
                <h2 className="section-title">
                  WAR trajectory <span className="aside">past · projected · p10–p90</span>
                </h2>
                {t ? (
                  <TrajectoryChart height={260} series={[{ trajectory: t, color: "var(--accent)", label: p.name }]} />
                ) : (
                  <div className="skeleton" style={{ height: 260 }} />
                )}
                <h2 className="section-title">
                  Season by season{" "}
                  {!!p.surplus.by_season?.length && (
                    <span className="aside">salary and surplus only while his club controls him</span>
                  )}
                </h2>
                {t && <Outlook p={p} t={t} underway={meta?.season_progress?.season ?? null} />}
                {hist && hist.points.length > 0 && (
                  <>
                    <h2 className="section-title">
                      Projection history <span className="aside">means · when they moved</span>
                    </h2>
                    <History h={hist} />
                  </>
                )}
              </div>
              <div>
                <h2 className="section-title">Profile</h2>
                <Bio p={p} />
                <PlayerFacts p={p} />
                <h2 className="section-title">
                  Comparable players{" "}
                  {comps && <span className="aside">{comps.comps.length} closest</span>}
                </h2>
                {comps ? <CompsList comps={comps.comps} /> : <div className="skeleton" style={{ height: 300 }} />}
                <p className="foot-note">
                  Each player at his most similar age. WAR is what he produced after it; + means he is still active, so the
                  total is still growing.
                </p>
              </div>
            </div>
          </>
        )}
      </main>
      <KeyboardBar showKeys={false} />
    </>
  );
}
