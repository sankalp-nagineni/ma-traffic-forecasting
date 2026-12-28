"""Forecasting experiment, milestone 3: gradient-boosted trees vs the linear model and baselines.

Same rows, features and periods as pipeline/linear_model.py (it calls `prepare`):

- Features: lag_24, lag_168, hour, weekday. Trees can split hour and weekday at any
  value, so they are given as plain numbers (no one-hot encoding).
- ONE HistGradientBoostingRegressor for all 39 stations (the design fixed in
  research.json before any scores existed). Unlike the 78 linear fits, it is not
  told which road a row comes from; it must infer the road's size from the lags.
- scikit-learn default settings with random_state=0, fitted once. No tuning.
  Default early stopping (more than 10,000 rows): a shuffled 10% of the TRAINING
  hours is set aside and not used to grow trees; training stops if the loss on
  that 10% fails to improve by more than 1e-7 for 10 rounds in a row (at most 100
  rounds). Validation and 2025 hours are never involved.
- Training and validation rows are the complete-lag rows used by the linear model,
  so the model's built-in handling of missing values is never used.
- Negative predictions are set to 0, as for the linear model.

    python -m pipeline.gbm_model
"""

import json
import math
import os
import platform
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

from pipeline.forecast import KEY, TEST_START, TRAIN_END, TRAIN_START, VALID_END, VALID_START, candidate_station_ids
from pipeline.linear_model import FEATURES, fit_linear, has_lags, prepare, summarise
from pipeline.paths import PROJECT_ROOT
from pipeline.tmas import load_all, vol_files

METHODS = ["seasonal_naive", "historical_average", "linear", "gbm"]
RANDOM_STATE = 0

RESULTS_JSON = PROJECT_ROOT / "datasets" / "forecast_validation_gbm.json"
RESULTS_CSV = PROJECT_ROOT / "datasets" / "forecast_validation_gbm_by_station.csv"


def make_model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(random_state=RANDOM_STATE)


def fit_gbm(train_rows: pd.DataFrame, valid: pd.DataFrame) -> tuple[pd.Series, dict]:
    """One model across every station-direction. Returns (predictions, fit details and timings)."""
    model = make_model()
    started = time.perf_counter()
    model.fit(train_rows[FEATURES], train_rows.volume)
    fit_seconds = time.perf_counter() - started

    rows = has_lags(valid)
    started = time.perf_counter()
    raw = model.predict(valid.loc[rows, FEATURES])
    predict_seconds = time.perf_counter() - started

    predicted = pd.Series(np.nan, index=valid.index, name="gbm")
    predicted[rows] = np.clip(raw, 0, None)
    held_out = math.ceil(model.validation_fraction * len(train_rows)) if model.do_early_stopping_ else 0
    return predicted, {
        "boosting_rounds_used": int(model.n_iter_),
        "max_rounds": int(model.max_iter),
        "early_stopping_used": bool(model.do_early_stopping_),
        "early_stopping_rule": (f"stop if the loss on the held-out training hours does not improve by more than "
                                f"{model.tol} for {model.n_iter_no_change} rounds in a row"),
        "training_hours_used_to_grow_trees": len(train_rows) - held_out,
        "training_hours_held_out_for_early_stopping": held_out,
        "predictions_clipped_to_zero": int((raw < 0).sum()),
        "fit_seconds": round(fit_seconds, 1),
        "predict_seconds": round(predict_seconds, 2),
    }


def comparison_table(hourly: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """All four methods on the same validation hours. Returns (scored rows, counts and fit details)."""
    train_rows, valid = prepare(hourly)
    valid["linear"], linear_clipped, _ = fit_linear(train_rows, valid)
    valid["gbm"], fit = fit_gbm(train_rows, valid)

    baseline_ok = valid.seasonal_naive.notna() & valid.historical_average.notna()
    linear_ok = baseline_ok & valid.lag_24.notna() & valid.linear.notna()        # the linear milestone's hours
    all_ok = linear_ok & valid.gbm.notna()
    counts = {
        "linear_milestone_hours": int(linear_ok.sum()),
        "excluded_no_gbm_prediction": int((linear_ok & valid.gbm.isna()).sum()),
        "common_eligible_hours": int(all_ok.sum()),
        "training_hours_used": int(len(train_rows)),
        "linear_predictions_clipped_to_zero": linear_clipped,
        "gbm": fit,
    }
    return valid[all_ok].rename(columns={"volume": "actual"}).reset_index(drop=True), counts


def station_comparison(by_station: pd.DataFrame) -> dict:
    """Road by road, so busy roads cannot hide poor results elsewhere."""
    best = by_station[[f"wape_{m}" for m in METHODS]].idxmin(axis=1).str.replace("wape_", "")
    return {
        "station_directions": len(by_station),
        "gbm_better_than_linear": int((by_station.wape_gbm < by_station.wape_linear).sum()),
        "gbm_worse_than_linear": int((by_station.wape_gbm > by_station.wape_linear).sum()),
        "gbm_better_than_same_hour_last_week": int((by_station.wape_gbm < by_station.wape_seasonal_naive).sum()),
        "lowest_wape_count": {m: int((best == m).sum()) for m in METHODS},
        "median_station_direction_wape": {m: round(float(by_station[f"wape_{m}"].median()), 4) for m in METHODS},
        "worst_station_direction_wape": {m: round(float(by_station[f"wape_{m}"].max()), 4) for m in METHODS},
    }


def build() -> tuple[dict, pd.DataFrame]:
    stations = candidate_station_ids()
    hourly = load_all(stations, before=TEST_START)
    scored, counts = comparison_table(hourly)
    overall, by_station = summarise(scored, METHODS)
    linear, gbm = overall["linear"]["wape"], overall["gbm"]["wape"]
    return {
        "generated_by": "python -m pipeline.gbm_model",
        "stage": ("validation only: gradient boosting vs linear regression and the two baselines, single run, "
                  "default settings, nothing tuned. Not the final experiment; no test-period (2025) data was read."),
        "rules": "docs/forecasting_rules.md",
        "training_period": [TRAIN_START.date().isoformat(), TRAIN_END.date().isoformat()],
        "validation_period": [VALID_START.date().isoformat(), VALID_END.date().isoformat()],
        "features": FEATURES,
        "model": (f"sklearn HistGradientBoostingRegressor, default settings, random_state={RANDOM_STATE}; one model "
                  "for all station-directions (no station identifier); negative predictions set to 0"),
        "stations_scored": int(scored.station_id.nunique()),
        "station_directions_scored": int(scored.groupby(KEY).ngroups),
        **counts,
        "actual_vehicles_in_scored_hours": int(scored.actual.sum()),
        "overall": overall,
        "gbm_wape_change_vs_linear_points": round(100 * (gbm - linear), 2),
        "gbm_wape_change_vs_same_hour_last_week_points": round(100 * (gbm - overall["seasonal_naive"]["wape"]), 2),
        "by_station_direction": station_comparison(by_station),
        "computer": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                     "machine": platform.machine(), "cpu_count": os.cpu_count(),
                     "note": "Timings are wall-clock seconds on this computer and change from run to run."},
    }, by_station


def main() -> None:
    if not vol_files():
        print("TMAS files not found in raw_public/tmas/; skipping the gradient-boosting run.")
        return
    summary, by_station = build()
    RESULTS_JSON.write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    by_station.to_csv(RESULTS_CSV, index=False)
    print(f"Wrote {RESULTS_JSON.relative_to(PROJECT_ROOT)} and {RESULTS_CSV.relative_to(PROJECT_ROOT)}")
    print(json.dumps(summary["overall"]), json.dumps(summary["gbm"]))


if __name__ == "__main__":
    main()
