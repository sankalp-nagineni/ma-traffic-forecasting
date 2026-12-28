"""Write datasets/app/research.json: the forecasting experiment's design, its status,
and facts about the FHWA TMAS data computed from the downloaded files.

The experiment is not finished, so `results` is null and `status` is
"in_progress". Nothing here is a forecast or a model score (validation scores
are in datasets/forecast_validation*.json, written by pipeline/forecast.py and
pipeline/linear_model.py). Every coverage number is counted from raw_public/tmas/
by this script. Stations are chosen using data before the test year only.

    python -m pipeline.build_research_status
"""

import json

import pandas as pd

from pipeline.download_tmas import BASE_URL, TMAS_DIR
from pipeline.paths import PROJECT_ROOT
from pipeline.tmas import HOURS, read_vol, vol_files

RESEARCH_JSON = PROJECT_ROOT / "datasets" / "app" / "research.json"
STATION_FILE = TMAS_DIR / "MA_2024 (TMAS).STA"

# Functional classes that are not interstates/freeways (FHWA codes 3-7; U = urban, R = rural)
NON_FREEWAY = {"3U", "4U", "5U", "6U", "7U", "3R", "4R", "5R", "6R", "7R"}
MIN_COVERAGE = 0.85
# Station selection may only look at data before the test period (2025).
SELECTION_START = pd.Timestamp("2022-01-01")
SELECTION_END = pd.Timestamp("2024-12-31")
DIRECTION_NAMES = {"1": "Northbound", "3": "Eastbound", "5": "Southbound", "7": "Westbound"}

DESIGN = {
    "question": ("For day-ahead hourly traffic forecasting at Massachusetts arterial count stations, "
                 "does a machine-learning model beat simple and statistical baselines, and how does "
                 "accuracy change as training history grows from 1 month to 30 months?"),
    "target": "Vehicles per hour at one station in one direction, predicted 24 hours ahead.",
    "information_rule": "Only counts recorded at least 24 hours before the predicted hour may be used.",
    "methods": [
        {"id": "seasonal_naive", "kind": "baseline", "name": "Same hour last week",
         "description": "The prediction is the count from exactly 168 hours earlier."},
        {"id": "historical_average", "kind": "baseline", "name": "Hour-of-week average",
         "description": "The average count for that hour and weekday over the training period."},
        {"id": "linear", "kind": "statistical", "name": "Seasonal linear regression",
         "description": ("Linear regression, one per station and direction, on the counts 24 and 168 hours earlier "
                         "plus hour-of-day and weekday indicators.")},
        {"id": "gbm", "kind": "machine_learning", "name": "Gradient-boosted trees",
         "description": ("One HistGradientBoostingRegressor trained across all selected stations, with the same four inputs "
                         "as the linear model; it is not told which station a row comes from.")},
    ],
    "splits": [
        {"id": "train", "name": "Training", "start": None, "end": "2024-06-30",
         "note": "Windows of 1, 3, 6, 12, 24 and 30 months ending on this date."},
        {"id": "validation", "name": "Validation", "start": "2024-07-01", "end": "2024-12-31",
         "note": "Used to choose settings. Models are then retrained up to 2024-12-31."},
        {"id": "test", "name": "Test", "start": "2025-01-01", "end": "2025-12-31",
         "note": "Used once, after every setting is fixed."},
    ],
    "metrics": [
        {"id": "wape", "name": "WAPE", "description": "Total absolute error divided by total observed volume."},
        {"id": "skill", "name": "Skill vs. same hour last week", "description": "1 - (method WAPE / seasonal-naive WAPE). Positive means better than the baseline."},
        {"id": "peak_wape", "name": "Peak-hour WAPE", "description": "WAPE for 7-9 AM and 4-6 PM only."},
        {"id": "station_wins", "name": "Station wins", "description": "Number of station-directions where a method has the lowest WAPE."},
    ],
    "scope_note": ("These stations are other Massachusetts roads. Results will describe forecasting on those roads; "
                   "they will not predict traffic or congestion on Hayden Rowe Street."),
}


def read_stations() -> pd.DataFrame:
    raw = pd.read_csv(STATION_FILE, sep="|", dtype=str)
    raw.columns = raw.columns.str.lower()
    stations = raw.drop_duplicates("station_id")[["station_id", "f_system", "latitude", "longitude", "station_location"]].copy()
    stations["latitude"] = stations.latitude.astype(float) / 1e6
    stations["longitude"] = -stations.longitude.str.strip().astype(float) / 1e6      # stored without the minus sign
    stations["station_location"] = stations.station_location.str.strip()
    return stations


def daily_totals(paths) -> tuple[pd.DataFrame, int]:
    """One row per station, direction and day: vehicles that day (lanes added). Also the record count."""
    parts, records = [], 0
    for path in paths:
        month = read_vol(path)
        records += len(month)
        month["vehicles"] = month[HOURS].sum(axis=1)
        parts.append(month.groupby(["station_id", "travel_dir", "date"], as_index=False).vehicles.sum())
    return pd.concat(parts, ignore_index=True), records


def coverage(daily: pd.DataFrame, total_days: int) -> pd.DataFrame:
    """Per station: the lowest share of usable days across its directions (a day with zero vehicles is not usable)."""
    usable = daily[daily.vehicles > 0]
    per_direction = usable.groupby(["station_id", "travel_dir"]).date.nunique().rename("days").reset_index()
    per_station = per_direction.groupby("station_id").agg(min_days=("days", "min"), directions=("travel_dir", "nunique"))
    per_station["coverage"] = per_station.min_days / total_days
    return per_station.reset_index()


# ---- Results: copied from the verified result files, never typed in -------------------------------

DATASETS_DIR = PROJECT_ROOT / "datasets"
RESULT_FILES = {
    "validation": "forecast_validation_gbm.json",           # baselines on the shared validation hours
    "windows": "forecast_validation_windows.json",          # training-window experiment (validation)
    "test": "forecast_test_2025.json",                      # final held-out test (frozen protocol)
    "test_roads": "forecast_test_2025_by_station.csv",
}
METHOD_INFO = {  # id in the result files -> (display id, name, kind)
    "seasonal_naive": ("seasonal_naive", "Same hour last week", "baseline"),
    "historical_average": ("historical_average", "Hour-of-week average", "baseline"),
    "linear_12": ("linear", "Linear regression", "statistical"),
    "gbm_12": ("gbm", "Gradient boosting", "machine_learning"),
}


def experiment_results(locations: dict) -> dict | None:
    """The numbers the app shows, read from the saved result files. None until the 2025 test exists."""
    paths = {k: DATASETS_DIR / f for k, f in RESULT_FILES.items()}
    if not all(p.exists() for p in paths.values()):
        return None
    validation = json.loads(paths["validation"].read_text())
    windows = json.loads(paths["windows"].read_text())
    test = json.loads(paths["test"].read_text())
    roads = pd.read_csv(paths["test_roads"], dtype={"station_id": str, "direction": str})
    primary = test["primary_sample"]

    full = {(r["window_months"], r["model"]): r for r in windows["results_on_all_milestone_hours"]}
    twelve = {"linear_12": full[(12, "linear")], "gbm_12": full[(12, "gbm")]}
    validation_methods = [
        {"id": METHOD_INFO[m][0], "name": METHOD_INFO[m][1], "kind": METHOD_INFO[m][2],
         "wape": (validation["overall"][m] if m in validation["overall"] else twelve[m])["wape"],
         "mae": (validation["overall"][m] if m in validation["overall"] else twelve[m])["mae"]}
        for m in METHOD_INFO]
    test_methods = [{"id": METHOD_INFO[m][0], "name": METHOD_INFO[m][1], "kind": METHOD_INFO[m][2],
                     **{k: r[k] for k in ("wape", "mae", "skill_vs_same_hour_last_week", "median_station_direction_wape",
                                          "worst_station_direction_wape", "station_directions_better_than_same_hour_last_week")}}
                    for m, r in primary["results"].items()]
    rename = {m: METHOD_INFO[m][0] for m in METHOD_INFO}
    curve = lambda rows: [{"months": w, **{r["model"]: r["wape"] for r in rows if r["window_months"] == w}}
                          for w in sorted({r["window_months"] for r in rows})]
    return {
        "source_files": [f"datasets/{f}" for f in RESULT_FILES.values()],
        "protocol": {"file": test["protocol"], "sha256": test["protocol_sha256"]},
        "validation": {
            "period": validation["validation_period"], "training_window_months": 12,
            "hours": validation["common_eligible_hours"], "stations": validation["stations_scored"],
            "station_directions": validation["station_directions_scored"], "methods": validation_methods,
            "note": ("Baselines from datasets/forecast_validation_gbm.json; 12-month models from the training-window "
                     "experiment scored on the same hours."),
        },
        "test": {
            "period": test["test_period"], "training_end": test["training_end"],
            "training_window_months": test["primary_window_months"],
            "hours": primary["hours"], "stations": primary["stations"], "station_directions": primary["station_directions"],
            "actual_vehicles": primary["actual_vehicles"], "methods": test_methods,
            "comparisons": [{**b, "method": rename[b["method"]], "compared_with": rename[b["compared_with"]]}
                            for b in primary["road_bootstrap"]],
            "bootstrap": primary["bootstrap"],
            "months_won": {k.replace("gbm_12", "gbm").replace("linear_12", "linear"): v for k, v in primary["months_won"].items()},
            "monthly_wape": [{"month": r["month"], **{rename[m]: r[m] for m in METHOD_INFO}} for r in primary["monthly_wape"]],
        },
        "windows": {
            "validation": {"hours": windows["common_eligible_hours"], "station_directions": windows["station_directions_scored"],
                           "end": "2024-06-30", "wape": curve(windows["results"])},
            "test": {"hours": test["window_sample"]["hours"], "station_directions": test["window_sample"]["station_directions"],
                     "end": "2024-12-31", "wape": curve(test["window_sample"]["results"])},
        },
        "roads": [{"station_id": r.station_id, "direction": DIRECTION_NAMES.get(r.direction, r.direction),
                   "location": locations.get(r.station_id, ""), "mean_hourly_volume": float(r.mean_hourly_volume),
                   "hours": int(r.hours),
                   **{rename[m]: float(getattr(r, f"wape_{m}")) for m in METHOD_INFO}}
                  for r in roads.itertuples()],
    }


def build() -> dict:
    paths = vol_files()
    daily, records = daily_totals(paths)
    start, end = daily.date.min(), daily.date.max()
    total_days = (end - start).days + 1
    stations = read_stations()
    selection_days = (SELECTION_END - SELECTION_START).days + 1
    before_test = daily[(daily.date >= SELECTION_START) & (daily.date <= SELECTION_END)]
    cov = coverage(before_test, selection_days).merge(stations, on="station_id", how="left")

    candidates = cov[cov.f_system.isin(NON_FREEWAY) & (cov.coverage >= MIN_COVERAGE) & (cov.directions == 2)]
    candidates = candidates.sort_values("station_id")
    example = candidates.iloc[0]
    example_daily = daily[daily.station_id == example.station_id].sort_values("date")

    results = experiment_results(dict(zip(candidates.station_id, candidates.station_location)))
    return {
        "schema_version": "1.1.0",
        "generated_by": "python -m pipeline.build_research_status",
        "status": "complete" if results else "in_progress",
        "status_note": (("All planned steps have been run: two baselines, linear regression and gradient boosting were "
                         "compared on validation data (Jul-Dec 2024), training windows of 1-30 months were compared, and "
                         "the chosen settings were tested once on 2025 under a protocol frozen beforehand.")
                        if results else
                        ("The data has been downloaded and checked, and the experiment design is fixed. The final 2025 "
                         "test has not been run, so no results are shown.")),
        "design": DESIGN,
        "results": results,
        "dataset": {
            "name": "FHWA Travel Monitoring Analysis System (TMAS), Continuous Count Station data",
            "source_url": BASE_URL,
            "measurement": "Vehicles counted per hour by permanent roadside counters, by direction and lane.",
            "state": "Massachusetts",
            "period_start": start.date().isoformat(),
            "period_end": end.date().isoformat(),
            "days_in_period": total_days,
            "monthly_files": len(paths),
            "records": records,
            "stations_with_data": int(daily.station_id.nunique()),
            "all_zero_station_days": int((daily.vehicles == 0).sum()),
            "selection_period_start": SELECTION_START.date().isoformat(),
            "selection_period_end": SELECTION_END.date().isoformat(),
            "candidate_rule": (f"Not a freeway (functional class 3-7), both directions present, and at least "
                               f"{MIN_COVERAGE:.0%} of days usable (more than zero vehicles) in each direction between "
                               f"{SELECTION_START.date().isoformat()} and {SELECTION_END.date().isoformat()}. "
                               f"Test-year (2025) data is not used to choose stations."),
            "candidate_count": len(candidates),
            "candidates": [
                {"station_id": r.station_id, "location": r.station_location, "functional_class": r.f_system,
                 "coverage_percent": round(100 * r.coverage, 1)}
                for r in candidates.itertuples()
            ],
        },
        "example_station": {
            "station_id": example.station_id,
            "location": example.station_location,
            "why": "The first selected station by ID, shown as an example.",
            "unit": "vehicles per day",
            "series": [
                {"direction": DIRECTION_NAMES.get(d, d),
                 "points": [{"date": t.date().isoformat(), "vehicles": int(v)}
                            for t, v in zip(rows.date, rows.vehicles)]}
                for d, rows in example_daily.groupby("travel_dir")
            ],
            "note": "Observed daily totals. Missing days are gaps in the line, not zeros; days with zero vehicles are shown as recorded.",
        },
    }


def main() -> None:
    if not vol_files():
        print("TMAS files not found in raw_public/tmas/; keeping the existing research.json. "
              "Run python -m pipeline.download_tmas first.")
        return
    RESEARCH_JSON.write_text(json.dumps(build(), indent=1, allow_nan=False) + "\n")
    print(f"Wrote {RESEARCH_JSON.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
