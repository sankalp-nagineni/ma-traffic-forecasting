import { useEffect, useMemo, useState } from "react";

import LineChart from "../components/LineChart.jsx";
import StateMessage from "../components/StateMessage.jsx";
import { useJson } from "../lib/useJson.js";
import { dateLabel, formatNumber, predictionDay, predictionDaySummary, stepDate, timeLabel } from "../lib/transform.js";

// The three lines, with the words a visitor sees.
export const LINES = {
  predicted: { label: "System's prediction", color: "var(--series-4)" },
  actual: { label: "Actual traffic (recorded)", color: "var(--series-1)" },
  lastWeek: { label: "Prediction based on the same hour last week", color: "var(--series-2)", dashed: true },
};
const TICKS = [0, 180, 360, 540, 720, 900, 1080, 1260, 1440].map((x) => ({ x, label: x === 1440 ? "" : timeLabel(x).replace(":00", "") }));
export const roadLabel = (r) => `${r.location} · ${r.direction.toLowerCase()}`;

/** Loads the list of roads, then one road's file at a time. */
export default function TrafficPredictions() {
  const index = useJson("forecasts/index.json");
  const [file, setFile] = useState(null);
  const [date, setDate] = useState(null);
  const roads = index.data?.roads ?? [];
  const roadInfo = roads.find((r) => r.file === file) ?? roads[0] ?? null;
  const road = useJson(roadInfo ? `forecasts/${roadInfo.file}` : null);

  useEffect(() => {                                   // start on the nearest road and its suggested date
    if (roads.length && file === null) {
      setFile(roads[0].file);
      setDate(roads[0].suggested_date);
    }
  }, [roads, file]);

  if (index.status === "loading") return <StateMessage kind="loading" title="Loading the list of roads…" />;
  if (index.status === "error") {
    return (
      <StateMessage kind="error" title="The predictions are not available in this copy of the app.">
        The rest of the page still works.
      </StateMessage>
    );
  }
  const chooseRoad = (next) => {
    const info = roads.find((r) => r.file === next);
    setFile(next);
    if (!date || !date.startsWith("2025")) setDate(info.suggested_date);
  };
  return (
    <PredictionView
      roads={roads} roadInfo={roadInfo} date={date} onRoad={chooseRoad} onDate={setDate}
      road={road.status === "ready" && road.data.station_id === roadInfo.station_id && road.data.direction === roadInfo.direction ? road.data : null}
      loading={road.status === "loading"} error={road.status === "error"}
    />
  );
}

/** The controls, chart and plain-English summary for one road and one day. */
export function PredictionView({ roads, roadInfo, road, date, onRoad, onDate, loading = false, error = false }) {
  const day = useMemo(() => predictionDay(road, date), [road, date]);
  const summary = predictionDaySummary(day);
  const series = day ? [
    { key: "actual", ...LINES.actual, points: day.actual },
    { key: "predicted", ...LINES.predicted, points: day.predicted },
    { key: "lastWeek", ...LINES.lastWeek, points: day.lastWeek },
  ] : [];
  const previous = stepDate(road, date, -1);
  const next = stepDate(road, date, 1);

  return (
    <div className="predictor">
      <div className="predictor-controls">
        <label className="field">
          <span>Road and direction</span>
          <select value={roadInfo?.file ?? ""} onChange={(e) => onRoad(e.target.value)}>
            {roads.map((r) => <option key={r.file} value={r.file}>{roadLabel(r)}</option>)}
          </select>
        </label>
        <label className="field">
          <span>Date in 2025</span>
          <input type="date" min="2025-01-01" max="2025-12-31" value={date ?? ""} onChange={(e) => onDate(e.target.value)} />
        </label>
        <div className="field field-buttons" role="group" aria-label="Move one day">
          <button type="button" className="button button-quiet" disabled={!previous} onClick={() => onDate(previous)}>← Previous day</button>
          <button type="button" className="button button-quiet" disabled={!next} onClick={() => onDate(next)}>Next day →</button>
        </div>
      </div>

      {loading && <StateMessage kind="loading" title="Loading this road's traffic…" />}
      {error && <StateMessage kind="error" title="This road's predictions could not be loaded.">Try another road.</StateMessage>}
      {road && !day && (
        <StateMessage kind="info" title="Pick a date in 2025">
          Predictions are only available for 1 January to 31 December 2025, the year kept separate to test the system.
        </StateMessage>
      )}

      {road && day && (
        <>
          <h3 className="predictor-title">
            {road.location}, {road.direction.toLowerCase()}: {dateLabel(day.date)}
          </h3>
          {day.counts.noData === 24 ? (
            <StateMessage kind="info" title="No recorded traffic on this road on this day">
              The counter has no data for this date, so there is nothing to compare. Try another day.
            </StateMessage>
          ) : (
            <>
              <LineChart
                series={series}
                xDomain={[0, 1440]}
                xTicks={TICKS}
                xFormat={(x) => `${timeLabel(x)} – ${timeLabel(x + 60)}`}
                yLabel="Vehicles per hour"
                showPoints
                height={300}
                ariaLabel={`Vehicles per hour on ${dateLabel(day.date)}: the system's prediction, the recorded traffic, and the same-hour-last-week prediction`}
              />
              <MissingNote counts={day.counts} />
              <DaySummary summary={summary} />
            </>
          )}
          <RoadRecord roadInfo={roadInfo} />
        </>
      )}
    </div>
  );
}

function MissingNote({ counts }) {
  const notes = [];
  if (counts.noData) notes.push(`${counts.noData} hour${counts.noData === 1 ? " has" : "s have"} no recorded traffic`);
  if (counts.noPrediction) notes.push(`${counts.noPrediction} hour${counts.noPrediction === 1 ? " has" : "s have"} no prediction because the count from the day before or the week before is missing`);
  if (counts.outOfService) notes.push(`the counter reported zero vehicles all day for ${counts.outOfService} hours, so it was treated as not working`);
  if (notes.length === 0) return <p className="chart-note">All 24 hours have a prediction and a recorded count. Hover over or tab to the chart to read exact numbers.</p>;
  return (
    <p className="chart-note">
      <strong>Gaps in the lines are real gaps.</strong> On this day, {notes.join("; ")}. Nothing has been filled in or estimated for those hours.
    </p>
  );
}

function DaySummary({ summary }) {
  if (!summary || summary.hours === 0) {
    return <p className="empty">There are no hours on this day with both a prediction and a recorded count to compare.</p>;
  }
  const { example } = summary;
  return (
    <div className="day-summary">
      <div className="stat">
        <span className="stat-value">{formatNumber(summary.averageDifference, 0)}</span>
        <span className="stat-label">vehicles: the average difference between the system's prediction and the actual traffic, per hour, on this day</span>
      </div>
      <div className="stat">
        <span className="stat-value">{formatNumber(summary.averageDifferenceLastWeek, 0)}</span>
        <span className="stat-label">vehicles: the same comparison for "same hour last week"</span>
      </div>
      <div className="stat">
        <span className="stat-value">{summary.closerHours} of {summary.hours}</span>
        <span className="stat-label">hours where the system's prediction was closer than "same hour last week"</span>
      </div>
      <p className="example">
        <strong>Example from this day:</strong> for {timeLabel(example.hour * 60)} – {timeLabel(example.hour * 60 + 60)}, the busiest
        hour, the system predicted {formatNumber(example.predicted, 0)} vehicles and {formatNumber(example.actual, 0)} were
        recorded, a difference of {formatNumber(example.difference, 0)} vehicles.
      </p>
      <p className="chart-note example">
        Single days vary: on some days the simple "same hour last week" guess does better. The fair comparison is over the
        whole year, shown below for this road.
      </p>
    </div>
  );
}

function RoadRecord({ roadInfo }) {
  if (!roadInfo) return null;
  return (
    <p className="callout">
      <strong>How this road did over all of 2025</strong> (from the test, not just this day): the system's predictions were off
      by about {formatNumber(100 * roadInfo.test_wape, 1)} vehicles for every 100 that passed, compared with{" "}
      {formatNumber(100 * roadInfo.last_week_wape, 1)} for "same hour last week". On average, an hourly prediction differed from
      the recorded count by {formatNumber(roadInfo.test_mae, 0)} vehicles. This road carries about{" "}
      {formatNumber(roadInfo.mean_hourly_volume, 0)} vehicles per hour on average.
    </p>
  );
}
