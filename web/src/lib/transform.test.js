// Run with: npm test   (uses Node's built-in test runner, no extra packages)
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  countMissing, dailyWithGaps, dateLabel, dayNumberToIso, methodResult, minutesFromTime, monthlySeries, niceScale, percentLabel, predictionDay, predictionDaySummary, roadsWhereBetter, stepDate, timeLabel, windowSeries,
} from "./transform.js";

test("time helpers", () => {
  assert.equal(minutesFromTime("07:15"), 435);
  assert.equal(timeLabel(435), "7:15 AM");
  assert.equal(timeLabel(0), "12:00 AM");
  assert.equal(timeLabel(15 * 60 + 15), "3:15 PM");
  assert.throws(() => minutesFromTime("seven"));
  assert.equal(dateLabel("2022-09-20"), "Tue 20 Sep 2022");
});

test("missing days become explicit gaps, never invented values", () => {
  const points = dailyWithGaps([
    { date: "2024-01-01", vehicles: 10 }, { date: "2024-01-02", vehicles: 12 }, { date: "2024-01-05", vehicles: 9 },
  ]);
  assert.deepEqual(points.map((p) => p.y), [10, 12, null, null, 9]);
  assert.equal(countMissing(points), 2);
  assert.equal(dayNumberToIso(points[2].x), "2024-01-03");
  assert.throws(() => dailyWithGaps([{ date: "2024-01-02", vehicles: 1 }, { date: "2024-01-01", vehicles: 1 }]));
});

test("axis scale covers the data with round steps", () => {
  assert.deepEqual(niceScale(234), { top: 250, step: 50 });
  assert.deepEqual(niceScale(40), { top: 40, step: 10 });
  assert.deepEqual(niceScale(38000), { top: 40000, step: 10000 });
  assert.deepEqual(niceScale(0), { top: 1, step: 0.25 });
});

test("forecasting result helpers", async () => {
  const { percentLabel, methodResult, windowSeries, monthlySeries, roadsWhereBetter } = await import("./transform.js");
  assert.equal(percentLabel(0.0989), "9.89%");
  assert.equal(percentLabel(0.114, 1), "11.4%");
  assert.equal(percentLabel(null), "–");
  assert.deepEqual(methodResult([{ id: "gbm", wape: 0.1 }], "gbm"), { id: "gbm", wape: 0.1 });
  assert.equal(methodResult([], "gbm"), null);
  const [gbm] = windowSeries([{ months: 1, gbm: 0.12 }, { months: 3, gbm: 0.1 }, { months: 6 }], [{ id: "gbm", label: "GB" }]);
  assert.deepEqual(gbm.points, [{ x: 0, y: 12 }, { x: 1, y: 10 }, { x: 2, y: null }]);   // a missing value stays a gap
  assert.equal(gbm.label, "GB");
  const [lin] = monthlySeries([{ month: "2025-01", linear: 0.11 }], [{ id: "linear" }]);
  assert.deepEqual(lin.points, [{ x: 0, y: 11 }]);
  assert.equal(roadsWhereBetter([{ a: 1, b: 2 }, { a: 3, b: 2 }, { a: 2, b: 2 }], "a", "b"), 1);
});

test("prediction day: values, gaps and status counts", async () => {
  const { predictionDay, predictionDaySummary, stepDate } = await import("./transform.js");
  const filled = (v) => Array.from({ length: 24 }, () => v);
  const road = {
    dates: ["2025-03-04", "2025-03-05"],
    status: ["s".repeat(22) + "nl", "n".repeat(24)],
    predicted: [[450, ...filled(100).slice(1, 22), null, null], filled(null)],
    actual: [[420, ...filled(110).slice(1, 22), null, 90], filled(null)],
    last_week: [[400, ...filled(100).slice(1, 22), null, null], filled(null)],
  };
  const day = predictionDay(road, "2025-03-04");
  assert.equal(day.predicted[0].y, 450);
  assert.equal(day.predicted[0].x, 0);
  assert.equal(day.actual[22].y, null);                       // no recorded data stays empty
  assert.equal(day.actual[23].y, 90);                         // recorded, but no prediction
  assert.equal(day.predicted[23].y, null);
  assert.deepEqual(day.counts, { scored: 22, noData: 1, outOfService: 0, noPrediction: 1 });
  const summary = predictionDaySummary(day);
  assert.equal(summary.hours, 22);
  assert.deepEqual(summary.example, { hour: 0, predicted: 450, actual: 420, lastWeek: 400, difference: 30 });
  assert.equal(summary.averageDifference, (30 + 21 * 10) / 22);
  assert.equal(predictionDay(road, "2024-12-31"), null);      // a date outside the file
  assert.equal(predictionDay(null, "2025-03-04"), null);
  assert.deepEqual(predictionDaySummary(predictionDay(road, "2025-03-05")), { hours: 0 });
  assert.equal(stepDate(road, "2025-03-04", 1), "2025-03-05");
  assert.equal(stepDate(road, "2025-03-05", 1), null);
  assert.equal(stepDate(road, "2025-03-04", -1), null);
});
