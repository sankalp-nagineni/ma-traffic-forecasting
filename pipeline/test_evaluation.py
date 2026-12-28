"""Final held-out test on 2025, following the frozen protocol in docs/test_protocol.md.

This is the only module that reads 2025 counts for modelling. It reuses the
validated code unchanged (prepare, fit_linear, fit_gbm, run_windows); only the
dates differ: training up to 2024-12-31, evaluation 2025-01-01 .. 2025-12-31.

Safeguards:
- It refuses to run if docs/test_protocol.md differs from the frozen version
  (checked with a SHA-256 fingerprint).
- It never overwrites saved results. If datasets/forecast_test_2025.json exists,
  a rerun only checks that the same numbers are reproduced.

    python -m pipeline.test_evaluation
"""

import hashlib
import json
import math

import numpy as np
import pandas as pd

from pipeline.forecast import KEY, TRAIN_START, candidate_station_ids, mae, wape
from pipeline.paths import PROJECT_ROOT
from pipeline.tmas import load_all, vol_files
from pipeline.window_experiment import MIN_LINEAR_TRAINING_HOURS, MODELS, WINDOW_MONTHS, run_windows

PROTOCOL = PROJECT_ROOT / "docs" / "test_protocol.md"
PROTOCOL_SHA256 = "abd89eb57db69f68c977a398a412bbdca1cf458077cc2a5ad2661d2cc9299afc"

TEST_PERIODS = {
    "train_start": TRAIN_START,                     # the hour-of-week average uses all history before 2025
    "train_end": pd.Timestamp("2024-12-31"),
    "eval_start": pd.Timestamp("2025-01-01"),
    "eval_end": pd.Timestamp("2025-12-31"),
}
PRIMARY_WINDOW = 12                                 # chosen on validation (lowest WAPE for both models)
PRIMARY = ["seasonal_naive", "historical_average", f"linear_{PRIMARY_WINDOW}", f"gbm_{PRIMARY_WINDOW}"]
NAMES = {"seasonal_naive": "Same hour last week", "historical_average": "Hour-of-week average",
         f"linear_{PRIMARY_WINDOW}": "Linear regression (12 months)", f"gbm_{PRIMARY_WINDOW}": "Gradient boosting (12 months)"}
GAPS = [(f"gbm_{PRIMARY_WINDOW}", f"linear_{PRIMARY_WINDOW}"), (f"gbm_{PRIMARY_WINDOW}", "seasonal_naive"),
        (f"linear_{PRIMARY_WINDOW}", "seasonal_naive")]
BOOTSTRAP_RESAMPLES = 2000
SEED = 0

RESULTS_JSON = PROJECT_ROOT / "datasets" / "forecast_test_2025.json"
RESULTS_CSV = PROJECT_ROOT / "datasets" / "forecast_test_2025_by_station.csv"


def protocol_fingerprint() -> str:
    return hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()


def check_protocol() -> None:
    if protocol_fingerprint() != PROTOCOL_SHA256:
        raise RuntimeError("docs/test_protocol.md has changed since it was frozen; the test will not run")


# ---- Metrics ----------------------------------------------------------------------------------

def method_summary(scored: pd.DataFrame, methods: list) -> dict:
    """WAPE, MAE, skill and road-by-road figures for each method on the same hours."""
    naive = wape(scored.actual, scored.seasonal_naive)
    by_road = {m: scored.groupby(KEY).apply(lambda g: wape(g.actual, g[m]), include_groups=False) for m in methods}
    out = {}
    for m in methods:
        out[m] = {
            "name": NAMES.get(m, m),
            "wape": round(wape(scored.actual, scored[m]), 4),
            "mae": round(mae(scored.actual, scored[m]), 2),
            "skill_vs_same_hour_last_week": round(1 - wape(scored.actual, scored[m]) / naive, 4),
            "median_station_direction_wape": round(float(by_road[m].median()), 4),
            "worst_station_direction_wape": round(float(by_road[m].max()), 4),
            "station_directions_better_than_same_hour_last_week": int((by_road[m] < by_road["seasonal_naive"]).sum()),
        }
    return out


def road_bootstrap(scored: pd.DataFrame, a: str, b: str, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED) -> dict:
    """95% interval for WAPE(a) - WAPE(b) when the station-directions are resampled with replacement.

    Each road's total error and total volume are kept together, so a resample is
    "a different set of roads like these".
    """
    roads = scored.groupby(KEY).apply(
        lambda g: pd.Series({"actual": g.actual.sum(), "err_a": (g.actual - g[a]).abs().sum(),
                             "err_b": (g.actual - g[b]).abs().sum()}), include_groups=False)
    actual, err_a, err_b = (roads[c].to_numpy() for c in ("actual", "err_a", "err_b"))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(roads), size=(resamples, len(roads)))
    gaps = (err_a[picks].sum(axis=1) - err_b[picks].sum(axis=1)) / actual[picks].sum(axis=1)
    low, high = np.percentile(gaps, [2.5, 97.5])
    observed = (err_a.sum() - err_b.sum()) / actual.sum()
    return {"method": a, "compared_with": b, "wape_gap_points": round(100 * observed, 2),
            "interval_95_points": [round(100 * low, 2), round(100 * high, 2)],
            "verdict": ("lower WAPE (interval excludes 0)" if high < 0 else
                        "higher WAPE (interval excludes 0)" if low > 0 else "no clear difference (interval includes 0)")}


def monthly(scored: pd.DataFrame, methods: list) -> tuple[list, dict]:
    """WAPE per calendar month, and in how many months each pairwise comparison is won."""
    rows = []
    for month, g in scored.groupby(scored.timestamp.dt.month):
        rows.append({"month": f"2025-{month:02d}", "hours": len(g),
                     **{m: round(wape(g.actual, g[m]), 4) for m in methods}})
    wins = {f"{a} beats {b}": sum(r[a] < r[b] for r in rows) for a, b in GAPS}
    return rows, wins


# ---- Run ----------------------------------------------------------------------------------------

def build() -> tuple[dict, pd.DataFrame]:
    check_protocol()
    stations = candidate_station_ids()
    hourly = load_all(stations, before=TEST_PERIODS["eval_end"] + pd.Timedelta(days=1))
    evaluated, window_common, details = run_windows(hourly, TEST_PERIODS)

    candidates = evaluated.milestone_hours                          # actual + both lags + hour-of-week average
    primary_ok = candidates & evaluated[PRIMARY].notna().all(axis=1)
    primary = evaluated[primary_ok]
    windows = evaluated[window_common]

    by_road = []
    for (station, direction), g in primary.groupby(KEY):
        by_road.append({"station_id": station, "direction": direction, "hours": len(g),
                        "mean_hourly_volume": round(g.actual.mean(), 1),
                        **{f"wape_{m}": round(wape(g.actual, g[m]), 4) for m in PRIMARY},
                        **{f"mae_{m}": round(mae(g.actual, g[m]), 2) for m in PRIMARY}})
    month_rows, month_wins = monthly(primary, PRIMARY)

    return {
        "generated_by": "python -m pipeline.test_evaluation",
        "stage": "final held-out test on 2025, run under the frozen protocol; settings chosen on validation only",
        "protocol": "docs/test_protocol.md",
        "protocol_sha256": protocol_fingerprint(),
        "training_end": "2024-12-31",
        "test_period": ["2025-01-01", "2025-12-31"],
        "primary_window_months": PRIMARY_WINDOW,
        "min_linear_training_hours": MIN_LINEAR_TRAINING_HOURS,
        "test_hours_counted": int(len(evaluated)),
        "eligible_hours": int(candidates.sum()),
        "excluded_from_eligible": {
            "missing_lag_24_or_168": int((evaluated.lag_24.isna() | evaluated.lag_168.isna()).sum()),
            "missing_hour_of_week_average": int(evaluated.historical_average.isna().sum()),
        },
        "primary_sample": {
            "hours": int(primary_ok.sum()),
            "excluded_eligible_hours_without_a_primary_prediction": int((candidates & ~primary_ok).sum()),
            "stations": int(primary.station_id.nunique()),
            "station_directions": int(primary.groupby(KEY).ngroups),
            "actual_vehicles": int(primary.actual.sum()),
            "results": method_summary(primary, PRIMARY),
            "road_bootstrap": [road_bootstrap(primary, a, b) for a, b in GAPS],
            "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": SEED, "unit": "station-direction"},
            "monthly_wape": month_rows,
            "months_won": month_wins,
        },
        "window_sample": {
            "hours": int(window_common.sum()),
            "stations": int(windows.station_id.nunique()),
            "station_directions": int(windows.groupby(KEY).ngroups),
            "windows": details,
            "results": [{"window_months": w, "model": m,
                         "wape": round(wape(windows.actual, windows[f"{m}_{w}"]), 4),
                         "mae": round(mae(windows.actual, windows[f"{m}_{w}"]), 2)}
                        for w in WINDOW_MONTHS for m in MODELS],
        },
        "scope": ("39 FHWA count stations on other Massachusetts roads. Not predictions or validated forecasts for "
                  "Hayden Rowe Street, and not a measure of congestion."),
    }, pd.DataFrame(by_road)


def without_timings(value):
    """Drop run-time fields (they change every run) before comparing results."""
    if isinstance(value, dict):
        return {k: without_timings(v) for k, v in value.items() if "seconds" not in k}
    if isinstance(value, list):
        return [without_timings(v) for v in value]
    return value


def reproduces(saved: dict, fresh: dict) -> bool:
    """The primary results must match exactly. The secondary training-window results may differ in the last
    rounded digit between computers (e.g. a MAE of 41.29 or 41.28), so they get a 0.1% tolerance."""
    def close(a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
        if isinstance(a, float) or (isinstance(a, int) and not isinstance(a, bool)):
            return isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-3)
        return a == b

    saved, fresh = without_timings(saved), without_timings(fresh)
    exact = lambda r: {k: v for k, v in r.items() if k != "window_sample"}
    return exact(saved) == exact(fresh) and close(saved["window_sample"], fresh["window_sample"])


def main() -> None:
    if not vol_files():
        print("TMAS files not found in raw_public/tmas/; skipping the 2025 test.")
        return
    summary, by_road = build()
    if RESULTS_JSON.exists():
        saved = json.loads(RESULTS_JSON.read_text())
        same = reproduces(saved, json.loads(json.dumps(summary)))
        if not same:
            raise RuntimeError("the 2025 test did not reproduce the saved results; nothing was overwritten")
        print(f"2025 test reproduced the saved results in {RESULTS_JSON.relative_to(PROJECT_ROOT)} (not overwritten)")
        return
    RESULTS_JSON.write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    by_road.to_csv(RESULTS_CSV, index=False)
    print(f"Wrote {RESULTS_JSON.relative_to(PROJECT_ROOT)} and {RESULTS_CSV.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
