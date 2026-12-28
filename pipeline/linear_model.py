"""Forecasting experiment, milestone 2: linear regression vs the two baselines.

Uses the rules, periods and baselines from pipeline/forecast.py (see
docs/forecasting_rules.md). New here:

- Features for each target hour: the count 24 hours earlier, the count 168 hours
  earlier, the hour of day and the day of the week. Nothing recorded less than
  24 hours before the target is used.
- One LinearRegression per station-direction, fitted on training hours only
  (2022-01-01 .. 2024-06-30). Each road keeps its own daily pattern.
- Hour and weekday are one-hot encoded (one column per hour / weekday, minus one
  of each). A sin/cos encoding would force one smooth wave per day and could not
  show separate morning and evening peaks.
- Negative predictions are set to 0 (counts cannot be negative). Decided before
  scoring; the number is reported.
- All three methods are scored on the same hours: the milestone-1 eligible hours
  that also have a count 24 hours earlier.

    python -m pipeline.linear_model
"""

import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from pipeline.forecast import (KEY, TEST_START, TRAIN_END, TRAIN_START, VALID_END, VALID_START, candidate_station_ids,
                               days, drop_outage_days, historical_average, lag_value, mae, wape)
from pipeline.paths import PROJECT_ROOT
from pipeline.tmas import load_all, vol_files

LAGS = (24, 168)
FEATURES = ["lag_24", "lag_168", "hour", "weekday"]
METHODS = ["seasonal_naive", "historical_average", "linear"]

RESULTS_JSON = PROJECT_ROOT / "datasets" / "forecast_validation_linear.json"
RESULTS_CSV = PROJECT_ROOT / "datasets" / "forecast_validation_linear_by_station.csv"


# ---- Features ---------------------------------------------------------------------------

def features(history: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """The four inputs for each target hour. Lags are NaN when that past hour is missing."""
    out = pd.DataFrame(index=targets.index)
    for hours in LAGS:
        out[f"lag_{hours}"] = lag_value(history, targets, hours)
    out["hour"] = targets.timestamp.dt.hour
    out["weekday"] = targets.timestamp.dt.dayofweek        # Monday = 0
    return out


def make_model():
    """One-hot hour and weekday (first category dropped), lags passed through as numbers."""
    encode = ColumnTransformer(
        [("calendar", OneHotEncoder(categories=[list(range(24)), list(range(7))], drop="first"), ["hour", "weekday"])],
        remainder="passthrough",
    )
    return make_pipeline(encode, LinearRegression())


# ---- Fit and compare ----------------------------------------------------------------------

# The periods for the validation run. The final test (pipeline/test_evaluation.py)
# passes its own: training up to 2024-12-31, evaluation in 2025.
VALIDATION = {"train_start": TRAIN_START, "train_end": TRAIN_END, "eval_start": VALID_START, "eval_end": VALID_END}


def prepare(hourly: pd.DataFrame, periods: dict = VALIDATION) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training rows (complete lags, training hours only) and evaluation rows with both baselines.

    Shared by every model, so all of them see the same rows and features. The
    evaluation rows are the validation half-year unless other `periods` are given.
    """
    after_eval = periods["eval_end"] + pd.Timedelta(days=1)
    if hourly.timestamp.max() >= after_eval:
        raise ValueError("test-period rows must be removed before validation" if periods is VALIDATION
                         else "rows after the evaluation period must be removed")
    clean = drop_outage_days(hourly)
    train = days(clean, periods["train_start"], periods["train_end"])

    # Training rows: features may only come from training hours as well.
    train_X = features(train, train)
    train_rows = pd.concat([train[KEY + ["timestamp", "volume"]], train_X], axis=1).dropna(subset=["lag_24", "lag_168"])
    if train_rows.timestamp.max() >= periods["eval_start"]:
        raise AssertionError("training data overlaps the evaluation period")

    # Evaluation rows: lags come from any earlier hour (training or evaluation), never the target itself.
    valid = days(clean, periods["eval_start"], periods["eval_end"]).copy()
    valid = pd.concat([valid, features(clean, valid)], axis=1)
    valid["seasonal_naive"] = valid.lag_168
    valid["historical_average"] = historical_average(train, valid)
    return train_rows, valid


def has_lags(valid: pd.DataFrame) -> pd.Series:
    return valid.lag_24.notna() & valid.lag_168.notna()


def fit_linear(train_rows: pd.DataFrame, valid: pd.DataFrame) -> tuple[pd.Series, int, pd.DataFrame]:
    """One linear model per station-direction. Returns (predictions, number clipped to 0, lag coefficients)."""
    predicted = pd.Series(np.nan, index=valid.index, name="linear")
    coefficients, clipped = [], 0
    for key, fit_rows in train_rows.groupby(KEY):
        rows = (valid.station_id == key[0]) & (valid.direction == key[1]) & has_lags(valid)
        if not rows.any():
            continue
        model = make_model().fit(fit_rows[FEATURES], fit_rows.volume)
        raw = model.predict(valid.loc[rows, FEATURES])
        clipped += int((raw < 0).sum())
        predicted[rows] = np.clip(raw, 0, None)
        lag_weights = dict(zip(model[0].get_feature_names_out(), model[-1].coef_))
        coefficients.append({"station_id": key[0], "direction": key[1], "training_hours": len(fit_rows),
                             "coef_lag_24": lag_weights["remainder__lag_24"], "coef_lag_168": lag_weights["remainder__lag_168"]})
    return predicted, clipped, pd.DataFrame(coefficients)


def comparison_table(hourly: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Fit one linear model per station-direction on training hours; predict validation hours.

    Returns (rows scored by all three methods, exclusion counts, fitted lag coefficients).
    """
    train_rows, valid = prepare(hourly)
    valid["linear"], clipped, coefficients = fit_linear(train_rows, valid)

    baseline_ok = valid.seasonal_naive.notna() & valid.historical_average.notna()     # the milestone-1 eligible hours
    all_ok = baseline_ok & valid.lag_24.notna() & valid.linear.notna()
    counts = {
        "baseline_eligible_hours": int(baseline_ok.sum()),
        "excluded_missing_lag_24": int((baseline_ok & valid.lag_24.isna()).sum()),
        "excluded_no_linear_model": int((baseline_ok & valid.lag_24.notna() & valid.linear.isna()).sum()),
        "common_eligible_hours": int(all_ok.sum()),
        "linear_predictions_clipped_to_zero": clipped,
        "training_hours_used": int(len(train_rows)),
    }
    scored = valid[all_ok].rename(columns={"volume": "actual"})
    return scored.reset_index(drop=True), counts, coefficients


def summarise(scored: pd.DataFrame, methods=METHODS) -> tuple[dict, pd.DataFrame]:
    """Overall and per station-direction WAPE and MAE for every method."""
    overall = {m: {"wape": round(wape(scored.actual, scored[m]), 4), "mae": round(mae(scored.actual, scored[m]), 2)}
               for m in methods}
    rows = []
    for (station, direction), g in scored.groupby(KEY):
        row = {"station_id": station, "direction": direction, "hours": len(g), "mean_hourly_volume": round(g.actual.mean(), 1)}
        for m in methods:
            row[f"wape_{m}"] = round(wape(g.actual, g[m]), 4)
            row[f"mae_{m}"] = round(mae(g.actual, g[m]), 2)
        rows.append(row)
    return overall, pd.DataFrame(rows)


def station_comparison(by_station: pd.DataFrame) -> dict:
    """How the linear model does road by road, so busy roads cannot hide poor results elsewhere."""
    w = by_station[[f"wape_{m}" for m in METHODS]]
    better = by_station.wape_linear < by_station.wape_seasonal_naive
    best = w.idxmin(axis=1).str.replace("wape_", "")
    return {
        "station_directions": len(by_station),
        "linear_better_than_same_hour_last_week": int(better.sum()),
        "linear_worse_than_same_hour_last_week": int((by_station.wape_linear > by_station.wape_seasonal_naive).sum()),
        "lowest_wape_count": {m: int((best == m).sum()) for m in METHODS},
        "median_station_direction_wape": {m: round(float(by_station[f"wape_{m}"].median()), 4) for m in METHODS},
        "worst_station_direction_wape": {m: round(float(by_station[f"wape_{m}"].max()), 4) for m in METHODS},
    }


def build() -> tuple[dict, pd.DataFrame]:
    stations = candidate_station_ids()
    hourly = load_all(stations, before=TEST_START)
    scored, counts, coefficients = comparison_table(hourly)
    overall, by_station = summarise(scored)
    naive = overall["seasonal_naive"]["wape"]
    return {
        "generated_by": "python -m pipeline.linear_model",
        "stage": ("validation only: linear regression vs the two baselines, single run, nothing tuned. "
                  "Not the final experiment; no test-period (2025) data was read."),
        "rules": "docs/forecasting_rules.md",
        "training_period": [TRAIN_START.date().isoformat(), TRAIN_END.date().isoformat()],
        "validation_period": [VALID_START.date().isoformat(), VALID_END.date().isoformat()],
        "features": FEATURES,
        "model": ("sklearn LinearRegression (default settings), one per station-direction; hour and weekday "
                  "one-hot encoded with the first category dropped; negative predictions set to 0"),
        "models_fitted": len(coefficients),
        "stations_scored": int(scored.station_id.nunique()),
        "station_directions_scored": int(scored.groupby(KEY).ngroups),
        **counts,
        "actual_vehicles_in_scored_hours": int(scored.actual.sum()),
        "overall": overall,
        "linear_wape_change_vs_same_hour_last_week_points": round(100 * (overall["linear"]["wape"] - naive), 2),
        "linear_skill_vs_same_hour_last_week": round(1 - overall["linear"]["wape"] / naive, 4),
        "by_station_direction": station_comparison(by_station),
        "median_lag_coefficients": {"lag_24": round(float(coefficients.coef_lag_24.median()), 3),
                                    "lag_168": round(float(coefficients.coef_lag_168.median()), 3)},
    }, by_station


def main() -> None:
    if not vol_files():
        print("TMAS files not found in raw_public/tmas/; skipping the linear model run.")
        return
    summary, by_station = build()
    RESULTS_JSON.write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    by_station.to_csv(RESULTS_CSV, index=False)
    print(f"Wrote {RESULTS_JSON.relative_to(PROJECT_ROOT)} and {RESULTS_CSV.relative_to(PROJECT_ROOT)}")
    print(json.dumps(summary["overall"]))


if __name__ == "__main__":
    main()
