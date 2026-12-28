// Pure data transformations for the app. No React here, so each function can be
// tested on its own (see transform.test.js). The pipeline already did every
// calculation that appears as a finding; these functions only filter, group and
// reshape generated rows for charts. They never fill in missing values: a
// missing value stays null and is drawn as a gap.

// ---- Time helpers -----------------------------------------------------------

/** "07:15" -> 435 (minutes after midnight) */
export function minutesFromTime(time) {
  const [h, m] = time.split(":").map(Number);
  if (!Number.isInteger(h) || !Number.isInteger(m)) throw new Error(`bad time: ${time}`);
  return h * 60 + m;
}

/** 435 -> "7:15 AM" */
export function timeLabel(minutes) {
  const h = Math.floor(minutes / 60) % 24;
  const m = minutes % 60;
  const suffix = h < 12 ? "AM" : "PM";
  const hour12 = h % 12 === 0 ? 12 : h % 12;
  return `${hour12}:${String(m).padStart(2, "0")} ${suffix}`;
}

const WEEKDAY = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

/** "2022-09-20" -> "Tue 20 Sep 2022" (read as a calendar date, no time zone shift) */
export function dateLabel(iso, { weekday = true } = {}) {
  if (!ISO_DATE.test(iso)) return iso;
  const [y, mo, d] = iso.split("-").map(Number);
  const date = new Date(Date.UTC(y, mo - 1, d));
  const month = date.toLocaleString("en-US", { month: "short", timeZone: "UTC" });
  const day = WEEKDAY[date.getUTCDay()].slice(0, 3);
  return `${weekday ? day + " " : ""}${d} ${month} ${y}`;
}

const ISO_DATE = /^\d{4}-\d{2}-\d{2}$/;

export function formatNumber(value, digits = 0) {
  if (value === null || value === undefined || Number.isNaN(value)) return "–";
  return value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** A tidy y axis: about five steps of 1, 2, 2.5 or 5 x 10^n that cover `max` (e.g. 234 -> 0, 50, ..., 250). */
export function niceScale(max) {
  if (!(max > 0)) return { top: 1, step: 0.25 };
  const rough = max / 5;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= rough);
  return { top: Math.ceil(max / step) * step, step };
}

// ---- TMAS daily series (research lab) -----------------------------------------------------

/**
 * Daily points -> [{x: day number, y}] with an explicit null for every missing day,
 * so the chart shows a gap instead of drawing a line across missing data.
 */
export function dailyWithGaps(points) {
  if (points.length === 0) return [];
  const toDay = (iso) => Date.parse(`${iso}T00:00:00Z`) / 86400000;
  const out = [];
  let previous = null;
  for (const p of points) {
    const day = toDay(p.date);
    if (previous !== null && day <= previous) throw new Error(`dates out of order at ${p.date}`);
    if (previous !== null) for (let d = previous + 1; d < day; d += 1) out.push({ x: d, y: null });
    out.push({ x: day, y: p.vehicles });
    previous = day;
  }
  return out;
}

export function dayNumberToIso(day) {
  return new Date(day * 86400000).toISOString().slice(0, 10);
}

export function countMissing(points) {
  return points.filter((p) => p.y === null).length;
}

// ---- Forecasting results (research lab) ---------------------------------------------------

/** 0.0989 -> "9.89%" (WAPE is stored as a fraction in the result files). */
export function percentLabel(fraction, digits = 2) {
  if (fraction === null || fraction === undefined || Number.isNaN(fraction)) return "–";
  return `${(100 * fraction).toFixed(digits)}%`;
}

/** Find one method's result row by id ("gbm", "linear", "seasonal_naive", "historical_average"). */
export function methodResult(methods, id) {
  return methods.find((m) => m.id === id) ?? null;
}

/**
 * Training-window curve -> one chart series per model. Window lengths are placed at equal
 * steps (1, 3, 6, 12, 24, 30 months are not evenly spaced in time) and y is WAPE in percent.
 */
export function windowSeries(curve, models) {
  return models.map(({ id, ...rest }) => ({
    key: id, ...rest,
    points: curve.map((row, i) => ({ x: i, y: row[id] === undefined || row[id] === null ? null : 100 * row[id] })),
  }));
}

/** Monthly WAPE rows -> one series per method, x = month index 0..11, y = WAPE in percent. */
export function monthlySeries(rows, methods) {
  return methods.map(({ id, ...rest }) => ({
    key: id, ...rest, points: rows.map((row, i) => ({ x: i, y: row[id] === undefined ? null : 100 * row[id] })),
  }));
}

/** How many roads method a has a lower WAPE than method b. */
export function roadsWhereBetter(roads, a, b) {
  return roads.filter((r) => r[a] < r[b]).length;
}

// ---- Traffic predictions (exported 2025 test predictions) --------------------------------------

/**
 * One day of one road's exported predictions, or null if the date is not in the file.
 * Values stay null where nothing was recorded or no prediction was made (never filled in).
 * x is minutes after midnight, so the chart can reuse the time helpers.
 */
export function predictionDay(road, date) {
  const i = road?.dates?.indexOf(date) ?? -1;
  if (i < 0) return null;
  const status = road.status[i];
  const points = (values) => values[i].map((y, hour) => ({ x: hour * 60, y }));
  const count = (letter) => [...status].filter((s) => s === letter).length;
  return {
    date, status,
    predicted: points(road.predicted), actual: points(road.actual), lastWeek: points(road.last_week),
    counts: { scored: count("s"), noData: count("n"), outOfService: count("o"), noPrediction: count("l") },
  };
}

/** Plain summary of one day: average differences, totals and the busiest hour as a worked example. */
export function predictionDaySummary(day) {
  if (!day) return null;
  const hours = day.predicted.map((p, h) => ({ hour: h, predicted: p.y, actual: day.actual[h].y, lastWeek: day.lastWeek[h].y }))
    .filter((h) => h.predicted !== null && h.actual !== null && h.lastWeek !== null);
  if (hours.length === 0) return { hours: 0 };
  const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
  const busiest = hours.reduce((a, b) => (b.actual > a.actual ? b : a));
  return {
    hours: hours.length,
    averageDifference: mean(hours.map((h) => Math.abs(h.actual - h.predicted))),
    averageDifferenceLastWeek: mean(hours.map((h) => Math.abs(h.actual - h.lastWeek))),
    closerHours: hours.filter((h) => Math.abs(h.actual - h.predicted) < Math.abs(h.actual - h.lastWeek)).length,
    totalActual: hours.reduce((a, h) => a + h.actual, 0),
    totalPredicted: hours.reduce((a, h) => a + h.predicted, 0),
    example: { ...busiest, difference: Math.abs(busiest.actual - busiest.predicted) },
  };
}

/** The neighbouring date in the file (step -1 or +1), or null at either end. */
export function stepDate(road, date, step) {
  const i = road?.dates?.indexOf(date) ?? -1;
  const j = i + step;
  return i < 0 || j < 0 || j >= road.dates.length ? null : road.dates[j];
}
