"""Forecasting experiment, milestone 1: two baselines scored on the validation half-year.

Rules (fixed before any model was scored; see docs/forecasting_rules.md):

1. Outage days. If a station-direction counted zero vehicles in all 24 hours of a
   day, the counter was almost certainly not working. Every hour of that day is
   removed: it is neither predicted nor used as a past value. A single zero hour on
   an otherwise normal day is kept as a real count.
2. Missing values are never filled in. An hour is eligible for scoring only if its
   actual count, its count 168 hours earlier, and its training average all exist.
3. Same observations. Both baselines are scored on exactly the eligible hours, so
   neither can skip hours that are hard for it.

Time boundaries:
    training     2022-01-01 .. 2024-06-30   (the hour-of-week average is computed here)
    validation   2024-07-01 .. 2024-12-31   (the hours that are predicted and scored)
    test         2025-01-01 ..              (never read here)

    python -m pipeline.forecast
"""

import json

import numpy as np
import pandas as pd

from pipeline.build_research_status import RESEARCH_JSON
from pipeline.paths import PROJECT_ROOT
from pipeline.tmas import load_all, vol_files

TRAIN_START = pd.Timestamp("2022-01-01")
TRAIN_END = pd.Timestamp("2024-06-30")      # last training day, inclusive
VALID_START = pd.Timestamp("2024-07-01")
VALID_END = pd.Timestamp("2024-12-31")      # last validation day, inclusive
TEST_START = pd.Timestamp("2025-01-01")
LAG_HOURS = 168                              # same hour last week

KEY = ["station_id", "direction"]
METHODS = ["seasonal_naive", "historical_average"]

RESULTS_JSON = PROJECT_ROOT / "datasets" / "forecast_validation.json"
RESULTS_CSV = PROJECT_ROOT / "datasets" / "forecast_validation_by_station.csv"


# ---- Rules ------------------------------------------------------------------------

def days(hourly: pd.DataFrame, first_day, last_day) -> pd.DataFrame:
    """The rows whose hour falls on first_day .. last_day (whole days, both inclusive)."""
    first_day, last_day = pd.Timestamp(first_day), pd.Timestamp(last_day)
    return hourly[(hourly.timestamp >= first_day) & (hourly.timestamp < last_day + pd.Timedelta(days=1))]


def drop_outage_days(hourly: pd.DataFrame) -> pd.DataFrame:
    """Rule 1: remove every hour of a station-direction-day whose 24 hours are all zero.

    The decision uses only that day's own counts, so it needs no future information.
    """
    day = hourly.timestamp.dt.floor("D")
    day_total = hourly.groupby([hourly.station_id, hourly.direction, day]).volume.transform("sum")
    return hourly[day_total > 0]


def hour_of_week(timestamps: pd.Series) -> pd.Series:
    """Monday 00:00 -> 0, Monday 01:00 -> 1, ..., Sunday 23:00 -> 167."""
    return timestamps.dt.dayofweek * 24 + timestamps.dt.hour


# ---- Baselines ---------------------------------------------------------------------

def lag_value(history: pd.DataFrame, targets: pd.DataFrame, hours: int) -> pd.Series:
    """The count exactly `hours` before each target hour, same station and direction (NaN if absent).

    Matched by timestamp, not by row position, so a missing day gives NaN instead of
    silently borrowing an older count, and stations or directions never mix.
    """
    shifted = history[KEY + ["timestamp", "volume"]].copy()
    shifted["timestamp"] += pd.Timedelta(hours=hours)              # the old count, moved to the hour it describes
    merged = targets[KEY + ["timestamp"]].merge(shifted, on=KEY + ["timestamp"], how="left", validate="one_to_one")
    return pd.Series(merged.volume.to_numpy(dtype=float), index=targets.index, name=f"lag_{hours}")


def seasonal_naive(history: pd.DataFrame, targets: pd.DataFrame) -> pd.Series:
    """Same hour last week: the count exactly 168 hours before each target hour (NaN if absent)."""
    return lag_value(history, targets, LAG_HOURS).rename("seasonal_naive")


def historical_average(train: pd.DataFrame, targets: pd.DataFrame) -> pd.Series:
    """The training-period mean for the same station, direction and hour of the week (NaN if none)."""
    means = (train.assign(how=hour_of_week(train.timestamp))
             .groupby(KEY + ["how"]).volume.mean().rename("historical_average").reset_index())
    merged = (targets[KEY].assign(how=hour_of_week(targets.timestamp))
              .merge(means, on=KEY + ["how"], how="left", validate="many_to_one"))
    return pd.Series(merged.historical_average.to_numpy(dtype=float), index=targets.index, name="historical_average")


# ---- Metric ------------------------------------------------------------------------

def wape(actual, predicted) -> float:
    """Weighted absolute percentage error: total |actual - predicted| / total actual."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("actual and predicted must be non-empty and the same length")
    if np.isnan(actual).any() or np.isnan(predicted).any():
        raise ValueError("WAPE refuses missing values; filter to eligible hours first")
    total = actual.sum()
    if total <= 0:
        raise ValueError("WAPE is undefined when the total actual volume is zero")
    return float(np.abs(actual - predicted).sum() / total)


def mae(actual, predicted) -> float:
    """Mean absolute error, in vehicles per hour. Same input checks as WAPE (except the zero total)."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("actual and predicted must be non-empty and the same length")
    if np.isnan(actual).any() or np.isnan(predicted).any():
        raise ValueError("MAE refuses missing values; filter to eligible hours first")
    return float(np.abs(actual - predicted).mean())


# ---- Validation run ------------------------------------------------------------------

def validation_table(hourly: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Both baselines for every validation hour, plus counts of what was excluded and why.

    Returns (eligible rows with actual and both predictions, exclusion counts).
    """
    if hourly.timestamp.max() >= TEST_START:
        raise ValueError("test-period rows must be removed before validation")
    clean = drop_outage_days(hourly)
    train = days(clean, TRAIN_START, TRAIN_END)
    if train.timestamp.max() >= VALID_START:
        raise AssertionError("training data overlaps validation")

    all_targets = days(hourly, VALID_START, VALID_END)
    targets = days(clean, VALID_START, VALID_END).copy()
    targets["seasonal_naive"] = seasonal_naive(clean, targets)        # lags may come from training or earlier validation days
    targets["historical_average"] = historical_average(train, targets)

    no_lag = targets.seasonal_naive.isna()
    no_average = targets.historical_average.isna()
    eligible = targets[~no_lag & ~no_average].rename(columns={"volume": "actual"})
    counts = {
        "validation_hours_counted": int(len(all_targets)),
        "removed_outage_day_hours": int(len(all_targets) - len(targets)),
        "excluded_missing_lag_168": int(no_lag.sum()),
        "excluded_missing_training_average": int(no_average.sum()),
        "excluded_both_missing": int((no_lag & no_average).sum()),
        "eligible_hours": int(len(eligible)),
    }
    return eligible.reset_index(drop=True), counts


def summarise(eligible: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Overall WAPE per method and WAPE per station-direction."""
    overall = {m: round(wape(eligible.actual, eligible[m]), 4) for m in METHODS}
    rows = []
    for (station, direction), g in eligible.groupby(KEY):
        rows.append({"station_id": station, "direction": direction, "eligible_hours": len(g),
                     "actual_vehicles": int(g.actual.sum()),
                     **{f"wape_{m}": round(wape(g.actual, g[m]), 4) for m in METHODS}})
    return overall, pd.DataFrame(rows)


def candidate_station_ids() -> list:
    """The stations chosen by build_research_status (coverage counted before the test period only)."""
    dataset = json.loads(RESEARCH_JSON.read_text())["dataset"]
    if pd.Timestamp(dataset["selection_period_end"]) >= TEST_START:
        raise ValueError("station selection used test-period data")
    return [c["station_id"] for c in dataset["candidates"]]


def build() -> tuple[dict, pd.DataFrame]:
    stations = candidate_station_ids()
    hourly = load_all(stations, before=TEST_START)
    eligible, counts = validation_table(hourly)
    overall, by_station = summarise(eligible)
    return {
        "generated_by": "python -m pipeline.forecast",
        "stage": "validation only: two baselines. Not the final experiment; no test-period (2025) data was read.",
        "rules": "docs/forecasting_rules.md",
        "training_period": [TRAIN_START.date().isoformat(), TRAIN_END.date().isoformat()],
        "validation_period": [VALID_START.date().isoformat(), VALID_END.date().isoformat()],
        "candidate_stations": len(stations),
        "stations_scored": int(eligible.station_id.nunique()),
        "station_directions_scored": int(eligible.groupby(KEY).ngroups),
        **counts,
        "actual_vehicles_in_eligible_hours": int(eligible.actual.sum()),
        "wape": overall,
    }, by_station


def main() -> None:
    if not vol_files():
        print("TMAS files not found in raw_public/tmas/; skipping the baseline validation run.")
        return
    summary, by_station = build()
    RESULTS_JSON.write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    by_station.to_csv(RESULTS_CSV, index=False)
    print(f"Wrote {RESULTS_JSON.relative_to(PROJECT_ROOT)} and {RESULTS_CSV.relative_to(PROJECT_ROOT)}")
    print(json.dumps(summary["wape"]))


if __name__ == "__main__":
    main()
