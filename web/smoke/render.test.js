// Every section must render with the real bundles, show the key numbers from them,
// and speak plain English outside the optional "details" sections.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { renderAll, renderPrediction } from "../.smoke/entry.js";

const read = (name) => JSON.parse(readFileSync(new URL(`../../datasets/app/${name}`, import.meta.url)));
const research = read("research.json");
const index = read("forecasts/index.json");
const html = renderAll(research);

// React's server renderer inserts <!-- --> between neighbouring text parts; remove them before matching.
const text = (markup) => markup.replace(/<!-- -->/g, "").replace(/\s+/g, " ");
const visible = (markup) => {                     // drop optional <details> sections (innermost first), then tags
  let out = markup;
  while (/<details[\s\S]*?<\/details>/.test(out)) out = out.replace(/<details(?:(?!<details)[\s\S])*?<\/details>/, " ");
  return text(out.replace(/<[^>]+>/g, " "));
};
// Same formatting as the app (formatNumber in src/lib/transform.js)
const per100 = (fraction, digits = 1) => (100 * fraction).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const method = (id) => research.results.test.methods.find((m) => m.id === id);

test("every section renders", () => {
  for (const [name, markup] of Object.entries(html)) assert.ok(markup.length > 400, name);
});

test("prediction page shows the verified 2025 results in plain words", () => {
  assert.equal(research.status, "complete");
  const lab = text(html.research);
  for (const id of ["gbm", "linear", "seasonal_naive", "historical_average"]) assert.ok(lab.includes(per100(method(id).wape)), id);
  assert.ok(lab.includes(`off by about ${per100(method("gbm").wape)} vehicles for every 100 that actually passed`));
  assert.match(lab, /tests on past dates in 2025/);
  assert.match(lab, /not<\/strong> been tested on Hayden Rowe Street/);
  assert.match(lab, /Can I rely on it for a road in my town today\?/);
  assert.match(lab, /No, not yet\./);
  assert.match(lab, /if the system predicts 450 vehicles for an hour and 420 are recorded, the difference is 30 vehicles/i);
  assert.ok(lab.includes(research.results.protocol.file));        // the frozen rules, in the optional details
});

test("comparison and window claims match the saved result files", () => {
  const lab = text(html.research).replace(/<[^>]+>/g, "");
  const { test: t, windows } = research.results;
  assert.ok(lab.includes(`${t.months_won["gbm beats linear"]} of ${t.monthly_wape.length} months`));
  const vsLinear = t.comparisons.find((c) => c.method === "gbm" && c.compared_with === "linear");
  const [low, high] = vsLinear.interval_95_points.map((v) => Math.abs(v).toFixed(2));
  assert.ok(lab.includes(`between ${high} and ${low} vehicles per 100`));
  for (const c of t.comparisons) {                                  // every range in the details, as saved
    const [lo, hi] = c.interval_95_points.map((v) => Math.abs(v).toFixed(2));
    assert.ok(lab.includes(`95% range ${hi} to ${lo}`), `${c.method} vs ${c.compared_with}`);
  }
  const at = (months, model) => windows.test.wape.find((r) => r.months === months)[model];
  assert.ok(lab.includes(`learning from 1 month of past traffic left the system off by ${per100(at(1, "gbm"))} vehicles per 100`));
  assert.ok(lab.includes(`learning from 12 months brought that down to ${per100(at(12, "gbm"))}`));
  const names = { gbm: "Prediction system", linear: "Simpler formula" };
  const periods = { test: "tested on 2025", validation: "earlier check, July–December 2024" };
  for (const [period, label] of Object.entries(periods)) {
    const curve = windows[period].wape;
    for (const model of ["gbm", "linear"]) {
      const v = (k) => curve.find((r) => r.months === k)[model];
      const share = Math.round((100 * (v(1) - v(6))) / (v(1) - v(12)));
      assert.ok(lab.includes(`${names[model]}, ${label}${per100(v(1), 2)}${per100(v(6), 2)}${per100(v(12), 2)}${share}%`), `${model} ${period}`);
    }
  }
});

test("prediction page shows no results while the test is unfinished, and survives a missing file", () => {
  const unfinished = text(html.researchUnfinished);
  assert.match(unfinished, /still in progress/);
  assert.ok(!unfinished.includes(`off by about ${per100(method("gbm").wape)}`));
  assert.match(text(html.researchMissing), /test results are not available/);
});

// ---- Traffic predictions panel ----------------------------------------------------------------------

const roadInfo = index.roads[0];
const road = read(`forecasts/${roadInfo.file}`);
const dayIndex = road.dates.indexOf(roadInfo.suggested_date);

test("prediction panel shows the three labelled lines and the day's real values", () => {
  const out = text(renderPrediction({ roads: index.roads, roadInfo, road, date: roadInfo.suggested_date }));
  assert.ok(out.includes("System&#x27;s prediction") || out.includes("System's prediction"));
  assert.match(out, /Actual traffic \(recorded\)/);
  assert.match(out, /Prediction based on the same hour last week/);
  assert.match(out, /Vehicles per hour/);
  assert.ok(out.includes(road.location));
  // The worked example uses the busiest recorded hour of the day, as exported
  const hours = road.actual[dayIndex].map((a, h) => ({ a, p: road.predicted[dayIndex][h], h })).filter((x) => x.a !== null && x.p !== null);
  const busiest = hours.reduce((x, y) => (y.a > x.a ? y : x));
  assert.ok(out.includes(`the system predicted ${Math.round(busiest.p).toLocaleString("en-US")} vehicles and ${busiest.a.toLocaleString("en-US")} were recorded`));
  // This road's 2025 record comes from the saved test results
  assert.ok(out.includes(`off by about ${per100(roadInfo.test_wape)} vehicles for every 100`));
  assert.match(out, /from the test, not just this day/);
});

test("prediction panel lists every road from the index", () => {
  const out = renderPrediction({ roads: index.roads, roadInfo, road, date: roadInfo.suggested_date });
  assert.equal(index.roads.length, 78);
  for (const r of index.roads) assert.ok(out.includes(`value="${r.file}"`), r.file);
});

test("prediction panel handles invalid dates, days without data and loading", () => {
  const outside = text(renderPrediction({ roads: index.roads, roadInfo, road, date: "2024-06-01" }));
  assert.match(outside, /Pick a date in 2025/);
  const empty = { ...road, status: road.status.map(() => "n".repeat(24)), actual: road.actual.map(() => Array(24).fill(null)),
    predicted: road.predicted.map(() => Array(24).fill(null)), last_week: road.last_week.map(() => Array(24).fill(null)) };
  assert.match(text(renderPrediction({ roads: index.roads, roadInfo, road: empty, date: "2025-03-04" })), /No recorded traffic on this road on this day/);
  assert.match(text(renderPrediction({ roads: index.roads, roadInfo, road: null, date: null, loading: true })), /Loading this road/);
  assert.match(text(renderPrediction({ roads: index.roads, roadInfo, road: null, date: null, error: true })), /could not be loaded/);
});

test("a day with missing hours explains the gaps instead of hiding them", () => {
  // A real day where traffic was recorded but no prediction could be made (an earlier count is missing)
  let found = null;
  for (const info of index.roads) {
    const data = read(`forecasts/${info.file}`);
    const i = data.status.findIndex((s) => s.includes("l"));
    if (i >= 0) { found = { info, data, date: data.dates[i], status: data.status[i] }; break; }
  }
  assert.ok(found, "the export should contain a day without predictions");
  const out = text(renderPrediction({ roads: index.roads, roadInfo: found.info, road: found.data, date: found.date }));
  const missing = [...found.status].filter((s) => s === "l").length;
  assert.ok(out.includes(`${missing} hour${missing === 1 ? " has" : "s have"} no prediction because the count from the day before or the week before is missing`));
  assert.match(out, /Gaps in the lines are real gaps/);
  assert.match(out, /Nothing has been filled in or estimated/);
});

// ---- Plain English outside the optional details ----------------------------------------------------

const JARGON = /\b(WAPE|MAE|gradient boosting|baseline|lag(ged)?|held-out|station-direction|pipeline|leakage|regression|validation|hyperparameter|NB\+SB|ATR [ABC]|FHWA|TMAS)\b/i;

test("visible text uses plain English (technical terms only inside optional details)", () => {
  for (const name of ["app", "research"]) {
    const found = visible(html[name]).match(JARGON);
    assert.equal(found, null, `${name}: "${found?.[0]}" in ${visible(html[name]).slice(Math.max(0, (found?.index ?? 0) - 80), (found?.index ?? 0) + 60)}`);
  }
  const panel = visible(renderPrediction({ roads: index.roads, roadInfo, road, date: roadInfo.suggested_date }));
  assert.equal(panel.match(JARGON), null);
});
