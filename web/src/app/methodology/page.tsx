import type { Metadata } from "next";
import { TopBar } from "@/components/TopBar";
import { KeyboardBar } from "@/components/KeyboardBar";
import { ValidationTable } from "@/components/ValidationTable";

export const metadata: Metadata = { title: "Methodology · Diamond Projections" };

export default function MethodologyPage() {
  return (
    <>
      <TopBar />
      <main className="doc">
        <h1>Methodology</h1>
        <p className="lede">
          Every player, from a 17-year-old in the DSL to a 35-year-old veteran, is ranked on one forward-looking value
          scale. Each ranking metric is a summary of one per-player distribution of future fWAR, built from historical
          comparables.
        </p>

        <h2>One paradigm, two feature pipelines</h2>
        <p>
          Front offices already think in comps, so the model does too. For each player we find the most similar
          historical player-seasons and look at what those players did <em>afterwards</em>. The weighted spread of those
          outcomes is the projection. Prospects and MLB players are described by different evidence, so they get
          different features. The paradigm and the output schema are the same for both.
        </p>
        <div className="pipeline">
          <div>
            <b>Prospect comp model</b>
            MiLB production translated to an MLB-equivalent scale (MiLBe), age vs level, plate discipline, injury
            history. Stats only: no scouting grades and no outcome tiers. The 100 nearest comps&apos; actual careers
            are the projection, and a WAR regression model sets their overall level. Validated walk-forward on four
            draft cohorts.
          </div>
          <div>
            <b>MLB comp model</b>
            kNN over historical (player, age, season) rows with known rest-of-career outcomes. wRC+, FIP−, Statcast,
            defense, injury, position, age.
          </div>
          <div>
            <b>Blend</b>
            Early-career players use both models. The weight moves to the MLB model as MLB PA/IP accumulate.
          </div>
          <div>
            <b>Trajectory</b>
            Simulated per-season fWAR draws for each player. Every metric and band on the site is read from these
            draws.
          </div>
        </div>

        <h3>The comp pool</h3>
        <p>
          MLB comps come from players who debuted in <strong>1995 or later</strong>. We do not restrict the pool to the
          Statcast era, because that would gut the depth of elite and old-age comps. Statcast-era features, including{" "}
          <strong>OAA</strong> (Savant, 2016+), are <em>bilaterally gated</em>: a feature only counts toward the
          distance when both the player and the comp have it. Before 2016, DRS/UZR (2002+) stand in for defense. MLB
          catcher framing is still a known gap.
        </p>
        <p>
          The comp list in each player&apos;s detail panel is the model&apos;s actual output. Similarity is a 0–100%
          rescaling of feature distance. A comp&apos;s outcome is the fWAR it produced <em>after</em> the matched age.
          A <code>+</code> marks a comp who is still active, so that outcome is a lower bound.
        </p>

        <h2>The three metrics</h2>
        <table>
          <thead>
            <tr>
              <th>Metric</th>
              <th>Definition</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>
                <strong>RoC fWAR</strong>
              </td>
              <td>Rest-of-career fWAR from next season until retirement. Shown as the expected value (mean of the simulated
                careers), with the p10–p90 range. Rankings use the mean: for a prospect who is either a bust or a star,
                the median sits near the bust outcome and hides the upside.</td>
            </tr>
            <tr>
              <td>
                <strong>Next-3-yr fWAR</strong>
              </td>
              <td>fWAR over the next three seasons. This is the win-now view.</td>
            </tr>
            <tr>
              <td>
                <strong>Surplus $M</strong>
              </td>
              <td>The value of projected fWAR over the seasons the club controls, minus what those seasons will cost.</td>
            </tr>
          </tbody>
        </table>
        <p>
          Bands are quantiles of the <strong>summed</strong> draws, not sums of per-season quantiles. A player&apos;s
          p90 career comes from their good scenarios stacking up across years. Adding each season&apos;s p90 would
          overstate it. That is also why p10 is often near zero late in a career: the draws include seasons where the
          player is no longer playing.
        </p>

        <h2>Surplus value and the $8M/WAR assumption</h2>
        <div className="formula">
          {`surplus = Σ  projected fWAR(season) × $8M
          season ∈ control horizon
        − expected cost over the same horizon`}
        </div>
        <ul>
          <li>
            <strong>Control horizon.</strong> For players on guaranteed deals, the horizon runs through the last
            guaranteed season. For minor-leaguers, pre-arb, and arbitration players, it runs through the season before
            free-agent eligibility (6.000 service years). Free agents have no horizon, so their surplus is $0.
          </li>
          <li>
            <strong>Expected cost.</strong> Remaining guaranteed salary, plus projected pre-arb and arbitration
            salaries.
          </li>
          <li>
            <strong>$8M per WAR, flat.</strong> This is a deliberately simple market price. It is not adjusted for
            inflation, for the nonlinear premium on stars, or for position. Real free-agent prices run higher, and
            the price paid for elite single-season WAR is convex. Treat surplus as a consistent ranking device, not an
            appraisal. Every surplus figure on the site scales linearly with this number.
          </li>
        </ul>
        <div className="callout">
          Club and player options, opt-outs, the qualifying offer, and draft-pick compensation are not modeled yet.
          Options are listed in the player detail panel for reference.
        </div>

        <h2>Validation</h2>
        <p>
          Everything is validated walk-forward. Models are fit only on data available as of a cutoff year, then scored
          against what actually happened afterwards. The slots below fill in from the live API as each phase
          finishes.
        </p>
        <ValidationTable />

        <h2>Known limitations</h2>
        <ul>
          <li>Catcher defense, framing especially, is missing from MiLB data, and catcher projections are less accurate.</li>
          <li>Two-way players are classified by their dominant volume.</li>
          <li>
            Mid-season minor-league league factors are provisional until enough cross-level transitions accumulate,
            around July.
          </li>
          <li>Ranks are over the full population, so filtering never renumbers them.</li>
        </ul>
      </main>
      <KeyboardBar showKeys={false} />
    </>
  );
}
