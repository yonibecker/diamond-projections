import type { Metadata } from "next";
import { TopBar } from "@/components/TopBar";
import { CalibrationChart } from "@/components/CalibrationChart";
import data from "@/data/track_record.json";

export const metadata: Metadata = { title: "Track record · Diamond Projections" };

type PType = "hitter" | "pitcher";
const TYPES: [PType, string][] = [
  ["hitter", "Hitters"],
  ["pitcher", "Pitchers"],
];

const f = (x: number | null | undefined, d = 2) => (x == null ? "—" : x.toFixed(d));
const signed = (x: number | null | undefined, d = 2) => (x == null ? "—" : `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x).toFixed(d)}`);

function ProspectTop({ type }: { type: PType }) {
  const rows = data.prospect_summary.filter((r) => r.type === type && r.horizon === "7-yr");
  const years = [...new Set(rows.map((r) => r.as_of))];
  return (
    <table>
      <thead>
        <tr>
          <th scope="col">As of</th>
          <th scope="col" className="num">Prospects</th>
          <th scope="col" className="num">Top 5% projected</th>
          <th scope="col" className="num">Top 5% realized</th>
          <th scope="col" className="num">All: projected</th>
          <th scope="col" className="num">All: realized</th>
        </tr>
      </thead>
      <tbody>
        {years.map((y) => {
          const all = rows.find((r) => r.as_of === y && r.cohort === "all holdout");
          const top = rows.find((r) => r.as_of === y && r.cohort === "top 5% projected");
          return (
            <tr key={y}>
              <td>{y}</td>
              <td className="num">{all?.n.toLocaleString()}</td>
              <td className="num">{f(top?.mean_pred)}</td>
              <td className="num">{f(top?.mean_real)}</td>
              <td className="num">{f(all?.mean_pred)}</td>
              <td className="num">{f(all?.mean_real)}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function War2() {
  return (
    <table>
      <thead>
        <tr>
          <th scope="col">As of</th>
          {TYPES.map(([t, label]) => (
            <th key={t} scope="col" className="num">
              {label}: AUC
            </th>
          ))}
          {TYPES.map(([t, label]) => (
            <th key={t} scope="col" className="num">
              {label}: predicted / realized
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {[...new Set(data.prospect_war2.map((r) => r.as_of))].map((y) => {
          const by = (t: PType) => data.prospect_war2.find((r) => r.as_of === y && r.type === t);
          return (
            <tr key={y}>
              <td>{y}</td>
              {TYPES.map(([t]) => (
                <td key={t} className="num">
                  {f(by(t)?.auc, 3)}
                </td>
              ))}
              {TYPES.map(([t]) => (
                <td key={t} className="num">
                  {f((by(t)?.mean_pred ?? 0) * 100, 1)}% / {f((by(t)?.rate ?? 0) * 100, 1)}%
                </td>
              ))}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function GrayZone() {
  const label: Record<string, string> = { "prospect only": "Prospect model alone", "MLB only": "MLB model alone", blend: "Blend (what the site uses)" };
  return (
    <table>
      <thead>
        <tr>
          <th scope="col">Players</th>
          <th scope="col">Source</th>
          <th scope="col" className="num">n</th>
          <th scope="col" className="num">Projected</th>
          <th scope="col" className="num">Realized</th>
          <th scope="col" className="num">RMSE</th>
          <th scope="col" className="num">Rank corr.</th>
        </tr>
      </thead>
      <tbody>
        {data.gray_zone.map((r) => (
          <tr key={r.type + r.source}>
            <td>{r.type === "hitter" ? "Hitters" : "Pitchers"}</td>
            <td>{label[r.source] ?? r.source}</td>
            <td className="num">{r.n.toLocaleString()}</td>
            <td className="num">{f(r.mean_pred)}</td>
            <td className="num">{f(r.mean_real)}</td>
            <td className="num">{f(r.rmse)}</td>
            <td className="num">{f(r.rho, 3)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function MLBByYear({ type }: { type: PType }) {
  const rows = data.mlb_summary.filter((r) => r.type === type && r.horizon === "next-3");
  const years = [...new Set(rows.map((r) => r.as_of))];
  return (
    <table>
      <thead>
        <tr>
          <th scope="col">As of</th>
          <th scope="col" className="num">Players</th>
          <th scope="col" className="num">Projected</th>
          <th scope="col" className="num">Realized</th>
          <th scope="col" className="num">Bias</th>
          <th scope="col" className="num">Rank corr.</th>
          <th scope="col" className="num">Top 10%: projected</th>
          <th scope="col" className="num">Top 10%: realized</th>
        </tr>
      </thead>
      <tbody>
        {years.map((y) => {
          const all = rows.find((r) => r.as_of === y && r.cohort === "all");
          const top = rows.find((r) => r.as_of === y && r.cohort.startsWith("top"));
          return (
            <tr key={y}>
              <td>{y}</td>
              <td className="num">{all?.n.toLocaleString()}</td>
              <td className="num">{f(all?.mean_pred)}</td>
              <td className="num">{f(all?.mean_real)}</td>
              <td className="num">{signed(all?.bias)}</td>
              <td className="num">{f(all?.rho, 3)}</td>
              <td className="num">{f(top?.mean_pred)}</td>
              <td className="num">{f(top?.mean_real)}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function VsMarcel() {
  const rows = data.mlb_vs_marcel.filter((r) => r.stratum === "ALL" || r.stratum.startsWith("age"));
  return (
    <table>
      <thead>
        <tr>
          <th scope="col">Players</th>
          <th scope="col">Group</th>
          <th scope="col" className="num">n</th>
          <th scope="col" className="num">Comp RMSE</th>
          <th scope="col" className="num">Marcel RMSE</th>
          <th scope="col" className="num">p10–p90 coverage</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.type + r.stratum}>
            <td>{r.type === "hitter" ? "Hitters" : "Pitchers"}</td>
            <td>{r.stratum === "ALL" ? "All" : r.stratum.replace("age ", "Age ")}</td>
            <td className="num">{r.n.toLocaleString()}</td>
            <td className="num">{f(r.comp_rmse)}</td>
            <td className="num">{f(r.marcel_rmse)}</td>
            <td className="num">{r.coverage == null ? "—" : `${Math.round(r.coverage * 100)}%`}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export default function TrackRecordPage() {
  return (
    <>
      <TopBar />
      <main className="doc" id="content">
        <h1>Track record</h1>
        <p className="lede">
          How the models would have done if we had run them in the past. Each check freezes the data at an earlier
          date, projects every player from what was known then, and scores the projection against what the players
          actually did afterwards.
        </p>
        <div className="callout">
          <strong>These are backtests, not live results.</strong> The site&apos;s own snapshots start on 12 November
          2026, so none of them can be scored until the 2027 season ends. In a backtest, the model never sees outcomes
          after its as-of date, and each year is scored with corrections fit on other years. Settings were still chosen
          by looking at these same years, so treat the numbers as slightly optimistic.
        </div>

        <h2>Prospects</h2>
        <p>
          Players with no MLB time, projected over the next seven seasons. Most prospects never reach the majors, so the
          average outcome is small; what matters is whether the players we rank highest really produce more, and
          whether the level is right.
        </p>
        <h3>Projected vs realized fWAR over 7 seasons</h3>
        <div className="calib-grid">
          {TYPES.map(([t, label]) => (
            <CalibrationChart
              key={t}
              title={label}
              points={data.prospect_calibration
                .filter((c) => c.type === t)
                .flatMap((c) => c.buckets.map((b) => ({ ...b, as_of: c.as_of })))}
            />
          ))}
        </div>
        <p className="mute">
          Each dot is a group of prospects with similar projections in one as-of year (2012, 2014, 2016, 2019). Dots on
          the dashed line were projected exactly right; above it, they did better than projected.
        </p>
        {TYPES.map(([t, label]) => (
          <div key={t}>
            <h3>{label}: mean 7-season fWAR</h3>
            <ProspectTop type={t} />
          </div>
        ))}
        <h3>Chance of a 2+ WAR career</h3>
        <p>
          The share of each prospect&apos;s simulated careers worth 2+ fWAR. AUC is the chance that a prospect who got
          there was rated above one who didn&apos;t (0.5 is a coin flip, 1.0 perfect).
        </p>
        <War2 />

        <h2>Early-career players</h2>
        <p>
          Prospects who already had some MLB time, next 3 seasons of fWAR, all four as-of years pooled. The site blends
          the two models, moving to the MLB model as MLB playing time grows.
        </p>
        <GrayZone />

        <h2>MLB players</h2>
        <p>
          Everyone with 50+ PA or 20+ IP in the as-of season, next 3 seasons of fWAR (2020 prorated to 162 games). Top
          10% is the players projected highest that year.
        </p>
        {TYPES.map(([t, label]) => (
          <div key={t}>
            <h3>{label}</h3>
            <MLBByYear type={t} />
          </div>
        ))}
        <h3>Against Marcel</h3>
        <p>
          Marcel is the standard simple baseline (a weighted average of recent seasons with aging). Next 3 seasons,
          as-of 2012, 2016, 2019 and 2022 pooled, before the final calibration step. Lower RMSE is better; coverage is
          how often the outcome landed inside the p10–p90 range (80% is the target).
        </p>
        <VsMarcel />

        <p className="mute" style={{ marginTop: 32 }}>
          From the walk-forward reports of {data.reports.trajectory} (trajectory layer) and {data.reports.mlb} (MLB comp
          model). RMSE is the typical miss in WAR; bias is projected minus realized; rank correlation is Spearman&apos;s ρ.
        </p>
      </main>
    </>
  );
}
