import { useMemo, useState } from "react";

import BarList from "../components/BarList.jsx";
import LineChart from "../components/LineChart.jsx";
import StateMessage from "../components/StateMessage.jsx";
import {
  countMissing, dailyWithGaps, dateLabel, dayNumberToIso, formatNumber, methodResult, monthlySeries, percentLabel,
  roadsWhereBetter, windowSeries,
} from "../lib/transform.js";
import TrafficPredictions from "./TrafficPredictions.jsx";

// Plain names for the four ways of predicting; technical names appear only in the optional details.
const METHODS = {
  gbm: { label: "Prediction system", color: "var(--series-4)", technical: "Gradient boosting (scikit-learn HistGradientBoostingRegressor), one model for all roads" },
  linear: { label: "Simpler formula", color: "var(--series-1)", technical: "Linear regression, one model per road and direction" },
  seasonal_naive: { label: "Same hour last week", color: "var(--series-2)", technical: "Seasonal naive: the count 168 hours earlier" },
  historical_average: { label: "Usual traffic for that hour and weekday", color: "var(--muted)", technical: "Hour-of-week average over all earlier data" },
};
const ORDER = ["gbm", "linear", "seasonal_naive", "historical_average"];
const SERIES_COLORS = ["var(--series-1)", "var(--series-3)"];
const toDay = (iso) => Date.parse(`${iso}T00:00:00Z`) / 86400000;
const per100 = (fraction, digits = 1) => formatNumber(100 * fraction, digits);

export default function ResearchLab({ state }) {
  return (
    <div className="page">
      <section className="page-intro">
        <p className="eyebrow">Traffic predictions · tested on Massachusetts roads</p>
        <h1>Can a computer predict how much traffic a road will carry?</h1>
        <p className="lead">
          This project tests a prediction system: it estimates how many vehicles will pass a road in each hour of
          the next day, then checks those estimates against what was actually recorded.
        </p>
        <ul className="read-first" aria-label="Before you start">
          <li><span className="rf-title">Past dates, not forecasts</span>These are <strong>tests on past dates in 2025</strong>, not forecasts for today, tomorrow or the coming months.</li>
          <li><span className="rf-title">Other roads, not Hayden Rowe</span>The roads are <strong>39 public traffic counters elsewhere in Massachusetts</strong>. The system has <strong>not</strong> been tested on Hayden Rowe Street.</li>
          <li><span className="rf-title">Vehicles, not congestion</span>It predicts the <strong>number of vehicles per hour</strong>. More vehicles do not always mean congestion (slow traffic and queues), which these counters do not measure.</li>
        </ul>
      </section>
      {state.status === "loading" && <StateMessage kind="loading" title="Loading the test results…" />}
      {state.status === "error" && (
        <StateMessage kind="error" title="The test results are not available in this copy of the app.">
          Please reload the page. If the problem continues, this copy of the app is missing its data file.
        </StateMessage>
      )}
      {state.status === "ready" && <Lab research={state.data} />}
    </div>
  );
}

function Lab({ research }) {
  const results = research.status === "complete" ? research.results : null;
  if (!results) {
    return (
      <StateMessage kind="progress" title="The test is still in progress: no results are shown yet">
        Results appear here only after the system has been tested once on dates kept separate for testing.
      </StateMessage>
    );
  }
  return (
    <>
      <Headline results={results} />
      <section className="panel panel-feature" aria-labelledby="predictions-heading">
        <p className="eyebrow">Try it</p>
        <h2 id="predictions-heading">Traffic predictions: pick a road and a day</h2>
        <p>
          Choose one of the 39 roads and any day in 2025. The chart shows, hour by hour, what the system predicted, what
          the traffic counter actually recorded, and a simple prediction that just repeats the count from the same hour one
          week earlier. Every prediction was made using only traffic counts from at least one day before.
        </p>
        <TrafficPredictions />
      </section>
      <HowItWorks />
      <WindowSection windows={results.windows} />
      <MethodComparison results={results} />
      <OtherRoads />
      <Details research={research} results={results} />
    </>
  );
}

// ---- The main result ----------------------------------------------------------------------------

function Headline({ results }) {
  const test = results.test;
  const gbm = methodResult(test.methods, "gbm");
  const naive = methodResult(test.methods, "seasonal_naive");
  return (
    <section className="panel panel-result" aria-labelledby="result-heading">
      <p className="eyebrow">How close were the predictions? · all of 2025</p>
      <h2 id="result-heading">
        The system's hourly predictions were off by about {per100(gbm.wape)} vehicles for every 100 that actually passed
      </h2>
      <p className="plain-english">
        <strong>In plain English:</strong> imagine 100 cars passing a counter over a few hours. Adding up how far each hourly
        prediction was from the real count, the system was off by about {per100(gbm.wape)} cars in total. Simply repeating the
        count from the same hour last week was off by about {per100(naive.wape)}.
      </p>
      <div className="stat-grid stat-grid-result">
        <div className="stat stat-primary">
          <span className="stat-value">{per100(gbm.wape)} <small>per 100 vehicles</small></span>
          <span className="stat-label">how far off the predictions were in total, across {test.stations} roads and every hour of 2025. Lower is better.</span>
        </div>
        <div className="stat">
          <span className="stat-value">{formatNumber(gbm.mae, 0)} <small>vehicles</small></span>
          <span className="stat-label">average difference between the predicted and the recorded count, per hour</span>
        </div>
        <div className="stat">
          <span className="stat-value">{formatNumber(100 * gbm.skill_vs_same_hour_last_week, 0)}% <small>smaller</small></span>
          <span className="stat-label">total error than "same hour last week" ({per100(naive.wape)} per 100)</span>
        </div>
      </div>
      <details className="explain">
        <summary>How are these numbers worked out?</summary>
        <p>
          <strong>Average difference:</strong> if the system predicts 450 vehicles for an hour and 420 are recorded, the
          difference is 30 vehicles. Averaging that over every hour gives {formatNumber(gbm.mae, 1)} vehicles.
        </p>
        <p>
          <strong>Per 100 vehicles:</strong> add up all those differences and divide by the total number of vehicles that
          passed. Busy roads naturally have bigger differences, so this "per 100 vehicles" figure is the fairer way to compare
          methods across busy and quiet roads.
        </p>
        <p>
          <strong>No peeking:</strong> the system learned from 2024 traffic only. 2025 was kept separate to test it, and
          the testing rules were written down before any 2025 result was calculated. Each prediction uses only counts recorded
          at least one day earlier.
        </p>
      </details>
    </section>
  );
}

function HowItWorks() {
  return (
    <section className="panel" aria-labelledby="how-heading">
      <h2 id="how-heading">How the system makes a prediction</h2>
      <p>To predict the traffic for one hour on one road, the system uses four pieces of information:</p>
      <ol className="plain-list numbered">
        <li>the traffic counted at the same hour <strong>the day before</strong>;</li>
        <li>the traffic counted at the same hour <strong>one week before</strong>;</li>
        <li>the <strong>hour of the day</strong>;</li>
        <li>the <strong>day of the week</strong>.</li>
      </ol>
      <p>
        It learned how these relate to the traffic that followed by studying a year of past counts (2024) from all 39 roads.
        It does <strong>not</strong> know about weather, holidays, school calendars, construction or special events, so
        unusual days are harder for it.
      </p>
      <details className="explain">
        <summary>How does it learn?</summary>
        <p>
          The system builds many small yes/no rules, such as "is it a weekday morning and was yesterday's count high?", each
          one correcting the mistakes of the rules before it. Together they produce an estimate. In technical terms this is
          called gradient boosting. A simpler formula (linear regression) was also tested for comparison.
        </p>
      </details>
    </section>
  );
}

// ---- Training-history experiment -----------------------------------------------------------------

const lowerFirst = (text) => text[0].toLowerCase() + text.slice(1);

function WindowSection({ windows }) {
  const months = windows.validation.wape.map((r) => r.months);
  const periods = [
    { id: "test", name: "tested on 2025", curve: windows.test.wape },
    { id: "validation", name: "earlier check, July–December 2024", curve: windows.validation.wape },
  ];
  const rows = periods.flatMap(({ id, name, curve }) => ["gbm", "linear"].map((model) => {
    const at = (k) => curve.find((r) => r.months === k)[model];
    return {
      key: `${id}-${model}`, label: `${METHODS[model].label}, ${name}`,
      one: at(1), six: at(6), twelve: at(12),
      shareBy6: (at(1) - at(6)) / (at(1) - at(12)),
      afterYear: Math.max(...curve.filter((r) => r.months > 12).map((r) => Math.abs(r[model] - at(12)))),
    };
  }));
  const testRows = rows.filter((r) => r.key.startsWith("test"));
  const slowest = rows.reduce((a, b) => (b.shareBy6 < a.shareBy6 ? b : a));
  const others = rows.filter((r) => r !== slowest);
  const gbmAlwaysLower = periods.every(({ curve }) => curve.every((r) => r.gbm < r.linear));
  const series = [
    ...windowSeries(windows.validation.wape, [
      { id: "gbm", label: "Prediction system, earlier check (Jul–Dec 2024)", color: METHODS.gbm.color },
      { id: "linear", label: "Simpler formula, earlier check (Jul–Dec 2024)", color: METHODS.linear.color },
    ]).map((s) => ({ ...s, key: `val-${s.key}` })),
    ...windowSeries(windows.test.wape, [
      { id: "gbm", label: "Prediction system, tested on 2025", color: METHODS.gbm.color, dashed: true },
      { id: "linear", label: "Simpler formula, tested on 2025", color: METHODS.linear.color, dashed: true },
    ]).map((s) => ({ ...s, key: `test-${s.key}` })),
  ];
  const testAt = (months, model) => windows.test.wape.find((r) => r.months === months)[model];
  return (
    <section className="panel" aria-labelledby="window-heading">
      <h2 id="window-heading">How much past traffic does the system need to learn from?</h2>
      <p className="conclusion">
        <strong>About a year.</strong> Tested on 2025, learning from 1 month of past traffic left the system off by{" "}
        {per100(testAt(1, "gbm"))} vehicles per 100; learning from 12 months brought that down to {per100(testAt(12, "gbm"))}.
        Using 24 or 30 months changed the result by at most {formatNumber(100 * Math.max(...testRows.map((r) => r.afterYear)), 2)} per 100.
        So a road without a permanent counter would need months of continuous counts before it could be forecast this way.
      </p>
      <LineChart
        series={series}
        xDomain={[0, months.length - 1]}
        xTicks={months.map((m, i) => ({ x: i, label: `${m} mo` }))}
        xFormat={(x) => `learned from ${months[x]} month${months[x] === 1 ? "" : "s"} of past traffic`}
        yFormat={(v) => formatNumber(v, 1)}
        yLabel="Off by (vehicles per 100)"
        yFrom={Math.floor(Math.min(...series.flatMap((s) => s.points.map((p) => p.y)).filter((y) => y !== null)) - 1)}
        height={320}
        showPoints
        ariaLabel="Line chart: prediction error per 100 vehicles against months of past traffic used for learning"
      />
      <p className="chart-note">
        Across the bottom: months of past traffic the system learned from. Up the side: how far off it was, per 100 vehicles
        (lower is better; the axis does not start at zero). Dashed lines with open dots: tested on 2025. Solid lines with
        filled dots: an earlier check on July–December 2024. {gbmAlwaysLower ? "The prediction system was more accurate than the simpler formula at every length, in both checks." : ""}
      </p>
      <details className="explain">
        <summary>The numbers behind this chart</summary>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col" className="col-location">Method and check</th>
                <th scope="col" className="num">1 month</th><th scope="col" className="num">6 months</th><th scope="col" className="num">12 months</th>
                <th scope="col" className="num">Share of the gain reached by 6 months</th>
                <th scope="col" className="num">Largest change after 12 months</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.key}>
                  <th scope="row" className="col-location">{r.label}</th>
                  <td className="num">{per100(r.one, 2)}</td><td className="num">{per100(r.six, 2)}</td><td className="num">{per100(r.twelve, 2)}</td>
                  <td className="num">{formatNumber(100 * r.shareBy6, 0)}%</td>
                  <td className="num">{formatNumber(100 * r.afterYear, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="chart-note">
          Values are vehicles off per 100 vehicles. "Share of the gain reached by 6 months" is how much of the improvement from
          1 to 12 months had already happened with 6 months of past traffic: at least{" "}
          {formatNumber(100 * Math.min(...others.map((r) => r.shareBy6)), 0)}% for {others.map((r) => lowerFirst(r.label)).join("; ")}.
          The exception is {lowerFirst(slowest.label)}, which kept improving between 6 and 12 months ({per100(slowest.six, 2)} to{" "}
          {per100(slowest.twelve, 2)}), so only {formatNumber(100 * slowest.shareBy6, 0)}% came by 6 months. Longer periods also
          cover more seasons, so "more data" and "more seasons" cannot be fully separated. Scored on{" "}
          {formatNumber(windows.test.hours)} hours in 2025 and {formatNumber(windows.validation.hours)} hours in July–December
          2024 that every length could predict; a road with less than one week of usable counts in a period was left out of that
          comparison.
        </p>
      </details>
    </section>
  );
}

// ---- Comparison with simpler methods ----------------------------------------------------------------

function MethodComparison({ results }) {
  const { test, validation, roads } = results;
  const comparison = (a, b) => test.comparisons.find((c) => c.method === a && c.compared_with === b);
  const vsLinear = comparison("gbm", "linear");
  const median = [...roads].map((r) => r.mean_hourly_volume).sort((a, b) => a - b)[Math.floor(roads.length / 2)];
  const linearWins = roads.filter((r) => r.linear < r.gbm);
  const quietLinearWins = linearWins.filter((r) => r.mean_hourly_volume < median).length;
  const [low, high] = vsLinear.interval_95_points.map((v) => Math.abs(v));
  return (
    <section className="panel" aria-labelledby="compare-heading">
      <h2 id="compare-heading">Is it better than simpler ways of predicting?</h2>
      <p>
        The system was compared with three simpler ways of guessing next-day traffic, all scored on the same{" "}
        {formatNumber(test.hours)} hours of 2025. A prediction system is only useful if it beats these.
      </p>
      <h3 className="bar-caption">How far off each method was in 2025 (vehicles per 100; lower is better)</h3>
      <BarList
        items={ORDER.map((id) => methodResult(test.methods, id)).map((m) => ({ id: m.id, label: METHODS[m.id].label, value: 100 * m.wape }))}
        unit="vehicles off per 100" format={(v) => v.toFixed(1)} color="var(--series-4)"
        ariaLabel="Prediction error per 100 vehicles in 2025, by method"
      />
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col">Method</th>
              <th scope="col" className="num">Off by, per 100 vehicles (2025)</th>
              <th scope="col" className="num">Average difference per hour (2025)</th>
              <th scope="col" className="num">Earlier check (Jul–Dec 2024)</th>
            </tr>
          </thead>
          <tbody>
            {ORDER.map((id) => {
              const t = methodResult(test.methods, id);
              const v = methodResult(validation.methods, id);
              return (
                <tr key={id} className={id === "gbm" ? "is-best" : undefined}>
                  <th scope="row">{METHODS[id].label}</th>
                  <td className="num">{per100(t.wape)}</td>
                  <td className="num">{formatNumber(t.mae, 0)} vehicles</td>
                  <td className="num">{v ? per100(v.wape) : "–"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <h3>Could this be luck?</h3>
      <ul className="plain-list">
        <li>
          The system beat the simpler formula in <strong>{test.months_won["gbm beats linear"]} of {test.monthly_wape.length} months</strong>{" "}
          and beat "same hour last week" on <strong>{roadsWhereBetter(roads, "gbm", "seasonal_naive")} of {roads.length}</strong> road
          locations and directions.
        </li>
        <li>
          To check that a few unusual roads were not behind the result, the comparison was repeated{" "}
          {formatNumber(test.bootstrap.resamples)} times on random re-draws of the roads. In 95% of them, the system was better
          than the simpler formula by between {formatNumber(high, 2)} and {formatNumber(low, 2)} vehicles per 100.
        </li>
        <li>
          It was not better everywhere: the simpler formula did better on {linearWins.length} of {roads.length} road locations and
          directions, {quietLinearWins === linearWins.length ? `all ${quietLinearWins}` : `${quietLinearWins} of them`} quieter
          than the typical road in the test.
        </li>
      </ul>
    </section>
  );
}

function OtherRoads() {
  return (
    <section className="panel panel-answer" aria-labelledby="rely-heading">
      <h2 id="rely-heading">Can I rely on it for a road in my town today?</h2>
      <p className="answer"><strong>No, not yet.</strong></p>
      <ul className="plain-list">
        <li>Its accuracy above applies to these 39 roads only. It has never been tested on Hayden Rowe Street, the road that started this project.</li>
        <li>It needs the traffic count from the day before and the week before, so it cannot be used on a road without a counter that runs all the time.</li>
        <li>It does not give live or future forecasts. Every prediction on this page is for a past date in 2025.</li>
        <li>It predicts vehicle counts, not congestion. Delays and queues would need different measurements.</li>
      </ul>
      <p>
        <strong>What would change that:</strong> a traffic counter left on the road for several months, ideally a full year.
        The system could then be tested there in the same way, using dates kept separate for testing.
      </p>
    </section>
  );
}

// ---- Optional technical details ---------------------------------------------------------------------

function Details({ research, results }) {
  const { design, dataset, example } = { ...research, example: research.example_station };
  return (
    <section className="details-section" aria-labelledby="details-heading">
      <h2 id="details-heading">For those who want the details</h2>
      <p className="panel-sub">Technical names, the testing rules, and the full results. Open any section.</p>

      <details className="explain panel">
        <summary>Technical names and settings</summary>
        <dl className="spec">
          {ORDER.map((id) => (<div key={id}><dt>{METHODS[id].label}</dt><dd>{METHODS[id].technical}</dd></div>))}
          <div><dt>Information used</dt><dd>Count 24 hours earlier, count 168 hours earlier, hour of day, day of week. No station identifier, weather, holiday or calendar inputs.</dd></div>
          <div><dt>Learning period</dt><dd>12 months (2024) for the final test, chosen on the July–December 2024 check before any 2025 data was used.</dd></div>
          <div><dt>"Off by, per 100 vehicles"</dt><dd>WAPE: total absolute error ÷ total recorded vehicles, × 100.</dd></div>
          <div><dt>"Average difference"</dt><dd>MAE: mean absolute error in vehicles per hour.</dd></div>
          <div><dt>Testing rules</dt><dd>Written down and fingerprinted before the 2025 test ({results.protocol.file}, SHA-256 {results.protocol.sha256.slice(0, 12)}…). The test was run once; nothing was tuned afterwards.</dd></div>
        </dl>
      </details>

      <details className="explain panel">
        <summary>All comparisons, with 95% ranges</summary>
        <ul className="plain-list">
          {results.test.comparisons.map((c) => {
            const [low, high] = c.interval_95_points;
            return (
              <li key={`${c.method}-${c.compared_with}`}>
                <strong>{METHODS[c.method].label} vs. {METHODS[c.compared_with].label.toLowerCase()}:</strong>{" "}
                {formatNumber(Math.abs(c.wape_gap_points), 2)} per 100 vehicles {c.wape_gap_points < 0 ? "lower" : "higher"} (95% range{" "}
                {formatNumber(Math.abs(high), 2)} to {formatNumber(Math.abs(low), 2)} {high < 0 ? "lower" : low > 0 ? "higher" : "either way"}).{" "}
                {high < 0 || low > 0 ? "The range excludes zero: a clear difference under the rule set before the test." : "The range includes zero: no clear difference."}
              </li>
            );
          })}
        </ul>
        <p className="chart-note">
          Ranges come from re-drawing the {results.roads.length} road locations and directions with replacement{" "}
          {formatNumber(results.test.bootstrap.resamples)} times. They describe variation between these roads in 2025 only.
        </p>
      </details>

      <details className="explain panel">
        <summary>Month by month in 2025</summary>
        <MonthlyChart test={results.test} />
      </details>

      <details className="explain panel">
        <summary>Road by road in 2025</summary>
        <RoadTable roads={results.roads} />
      </details>

      <details className="explain panel">
        <summary>The research design and the data source</summary>
        <p className="question">{design.question}</p>
        <dl className="spec">
          <dt>What is predicted</dt><dd>{design.target}</dd>
          <dt>Information rule</dt><dd>{design.information_rule}</dd>
          <dt>Scope</dt><dd>{design.scope_note}</dd>
        </dl>
        <h3>Periods</h3>
        <ol className="timeline">
          {design.splits.map((s) => (
            <li key={s.id} className={`timeline-${s.id}`}>
              <strong>{s.name}</strong>
              <span>{s.start ? `${dateLabel(s.start, { weekday: false })} – ` : "up to "}{dateLabel(s.end, { weekday: false })}</span>
              <p>{s.note}</p>
            </li>
          ))}
        </ol>
        <ExampleStation example={example} splits={design.splits} dataset={dataset} />
        <h3>The public data</h3>
        <p className="panel-sub">
          {dataset.name}. <a href={dataset.source_url} target="_blank" rel="noreferrer">FHWA download page</a>.{" "}
          {formatNumber(dataset.records)} records from {dataset.monthly_files} monthly files, {dataset.stations_with_data} Massachusetts
          counters; {dataset.candidate_count} were used. Selection rule: {dataset.candidate_rule}
        </p>
        <CandidateTable candidates={dataset.candidates} />
      </details>
    </section>
  );
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function MonthlyChart({ test }) {
  const label = (row) => MONTHS[Number(row.month.slice(5, 7)) - 1];
  const hardest = [...test.monthly_wape].sort((a, b) => b.gbm - a.gbm).slice(0, 3).map(label);
  const series = monthlySeries(test.monthly_wape, ORDER.map((id) => ({ id, ...METHODS[id] })));
  return (
    <>
      <LineChart
        series={series}
        xDomain={[0, test.monthly_wape.length - 1]}
        xTicks={test.monthly_wape.map((r, i) => ({ x: i, label: label(r) }))}
        xFormat={(x) => `${label(test.monthly_wape[x])} ${test.monthly_wape[x].month.slice(0, 4)}`}
        yFormat={(v) => formatNumber(v, 1)}
        yLabel="Off by (vehicles per 100)"
        yFrom={Math.floor(Math.min(...series.flatMap((s) => s.points.map((p) => p.y)).filter((y) => y !== null)) - 1)}
        height={280}
        ariaLabel="Line chart of prediction error per 100 vehicles by month of 2025 for each method"
      />
      <p className="chart-note">
        The axis does not start at zero. The hardest months for the prediction system were {hardest.join(", ")}. The data does
        not show why: holidays, school breaks and winter weather are all possible, and the system knows about none of them.
      </p>
    </>
  );
}

function RoadTable({ roads }) {
  const [showAll, setShowAll] = useState(false);
  const sorted = [...roads].sort((a, b) => a.mean_hourly_volume - b.mean_hourly_volume);
  const shown = showAll ? sorted : sorted.slice(0, 10);
  return (
    <>
      <p className="panel-sub">Vehicles off per 100 for each road location and direction in 2025, quietest first. The lowest value in each row is highlighted.</p>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col">Counter</th><th scope="col" className="col-location">Location (as recorded by FHWA)</th>
              <th scope="col" className="num">Vehicles per hour</th>
              {ORDER.map((id) => <th key={id} scope="col" className="num">{METHODS[id].label}</th>)}
            </tr>
          </thead>
          <tbody>
            {shown.map((r) => {
              const best = ORDER.reduce((a, b) => (r[b] < r[a] ? b : a));
              return (
                <tr key={`${r.station_id}-${r.direction}`}>
                  <td><code>{r.station_id}</code><span className="cell-note">{r.direction}</span></td>
                  <td className="col-location">{r.location}</td>
                  <td className="num">{formatNumber(r.mean_hourly_volume, 0)}</td>
                  {ORDER.map((id) => <td key={id} className={`num${id === best ? " cell-best" : ""}`}>{per100(r[id])}</td>)}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <button type="button" className="button button-quiet" onClick={() => setShowAll((v) => !v)}>
        {showAll ? "Show the 10 quietest only" : `Show all ${roads.length}`}
      </button>
    </>
  );
}

function ExampleStation({ example, splits, dataset }) {
  const series = useMemo(() => example.series.map((s, i) => ({
    key: s.direction, label: s.direction, color: SERIES_COLORS[i % SERIES_COLORS.length], points: dailyWithGaps(s.points),
  })), [example]);
  const start = toDay(dataset.period_start);
  const end = toDay(dataset.period_end);
  const bands = splits.map((s) => ({
    from: s.start ? toDay(s.start) : start, to: toDay(s.end) + 1, label: s.name, tone: s.id,
  }));
  const ticks = [];
  for (let year = Number(dataset.period_start.slice(0, 4)); year <= Number(dataset.period_end.slice(0, 4)); year += 1) {
    ticks.push({ x: toDay(`${year}-01-01`), label: String(year) });
  }

  return (
    <section aria-labelledby="example-heading">
      <h3 id="example-heading">What a permanent traffic counter records</h3>
      <p className="panel-sub">
        Station {example.station_id}, {example.location} · observed {example.unit}. {example.why}
      </p>
      <LineChart
        series={series}
        xDomain={[start, end + 1]}
        xTicks={ticks}
        xFormat={(x) => dateLabel(dayNumberToIso(x))}
        yLabel="Vehicles per day"
        bands={bands}
        height={300}
        ariaLabel={`Daily traffic at FHWA station ${example.station_id}, 2022 to 2025, with the training, validation and test periods shaded`}
      />
      <p className="chart-note">
        {example.note} Missing days in this example: {series.map((s) => `${s.label} ${countMissing(s.points)}`).join(", ")}.
        Shaded areas show which period each part of the experiment will use.
      </p>
    </section>
  );
}

function CandidateTable({ candidates }) {
  const [showAll, setShowAll] = useState(false);
  const shown = showAll ? candidates : candidates.slice(0, 8);
  return (
    <>
      <div className="table-wrap">
        <table>
          <thead>
            <tr><th scope="col">Station</th><th scope="col">Location</th><th scope="col">Road class</th><th scope="col" className="num">Usable days</th></tr>
          </thead>
          <tbody>
            {shown.map((c) => (
              <tr key={c.station_id}>
                <td><code>{c.station_id}</code></td>
                <td>{c.location}</td>
                <td>{c.functional_class}</td>
                <td className="num">{formatNumber(c.coverage_percent, 1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {candidates.length > 8 && (
        <button type="button" className="button button-quiet" onClick={() => setShowAll((v) => !v)}>
          {showAll ? "Show fewer" : `Show all ${candidates.length} stations`}
        </button>
      )}
      <p className="chart-note">Road class is FHWA's functional class: 3 = other principal arterial, 4 = minor arterial, 5–6 = collector; U = urban, R = rural.</p>
    </>
  );
}
