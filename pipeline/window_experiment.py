"""Forecasting experiment, milestone 4: how much training history do the models need?

Linear regression and gradient boosting are trained on windows of 1, 3, 6, 12, 24
and 30 months, all ending 2024-06-30, and scored on the same validation hours
(2024-07-01 .. 2024-12-31). Rules fixed before any window was scored
(docs/forecasting_rules.md, section 7):

- Strict window rule: a training row is used only if its target hour AND both lag
  hours (24 and 168 hours earlier) are inside the window. A window stands for "all
  the counts you have", so the first 7 days of each window give no training rows.
  The 30-month window is therefore identical to the earlier linear and
  gradient-boosting runs, which this module's tests check.
- Validation features do not depend on the window: a validation hour's lags come
  from the hours just before it (late June or earlier validation days), as if the
  counter kept running. So every window is scored on the same candidate hours.
- A per-road linear model needs at least 168 complete-lag training hours in the
  window; otherwise that road gets no linear model for that window (counted).
- Features, settings, clipping and random_state are unchanged. Nothing is tuned.
- The main comparison uses only hours that every window and both models predict.
  A second table scores, on all of the earlier milestones' hours, every window and
  model that can predict all of them (so the 30-month rows equal the earlier runs).

    python -m pipeline.window_experiment
"""

import json
import time

import pandas as pd

from pipeline.forecast import KEY, TEST_START, TRAIN_START, VALID_END, VALID_START, candidate_station_ids, mae, wape
from pipeline.gbm_model import fit_gbm
from pipeline.linear_model import LAGS, VALIDATION, fit_linear, has_lags, prepare
from pipeline.paths import PROJECT_ROOT
from pipeline.tmas import load_all, vol_files

WINDOW_MONTHS = [1, 3, 6, 12, 24, 30]
MIN_LINEAR_TRAINING_HOURS = 168
MODELS = ["linear", "gbm"]

RESULTS_JSON = PROJECT_ROOT / "datasets" / "forecast_validation_windows.json"
RESULTS_CSV = PROJECT_ROOT / "datasets" / "forecast_validation_windows_by_station.csv"


def window_start(months: int, eval_start: pd.Timestamp = VALID_START) -> pd.Timestamp:
    """First day of a window of `months` months ending the day before eval_start (1 -> 2024-06-01)."""
    start = eval_start - pd.DateOffset(months=months)
    if start < TRAIN_START:
        raise ValueError(f"a {months}-month window would start before the data ({start.date()})")
    return start


def window_rows(train_rows: pd.DataFrame, months: int, eval_start: pd.Timestamp = VALID_START) -> pd.DataFrame:
    """Strict rule: keep training rows whose target and both lags fall inside the window.

    The longest lag is 168 hours, so that means target hours from window start + 7 days on.
    """
    first_target = window_start(months, eval_start) + pd.Timedelta(hours=max(LAGS))
    rows = train_rows[train_rows.timestamp >= first_target]
    if rows.timestamp.max() >= eval_start:
        raise AssertionError("window rows go past the end of training")
    return rows


def run_windows(hourly: pd.DataFrame, periods: dict = VALIDATION) -> tuple[pd.DataFrame, pd.Series, list]:
    """Fit both models on every window. Returns (evaluation rows with all predictions, common-hours mask, per-window details).

    Validation by default; the final test passes its own periods (windows then end 2024-12-31).
    """
    eval_start = periods["eval_start"]
    train_rows, valid = prepare(hourly, periods)
    candidates = valid.seasonal_naive.notna() & valid.historical_average.notna() & has_lags(valid)   # the earlier milestones' hours
    roads = valid[candidates].groupby(KEY).ngroups
    details = []
    for months in WINDOW_MONTHS:
        rows = window_rows(train_rows, months, eval_start)
        enough = rows.groupby(KEY).timestamp.transform("size") >= MIN_LINEAR_TRAINING_HOURS

        started = time.perf_counter()
        linear, linear_clipped, coefficients = fit_linear(rows[enough], valid)
        linear_seconds = time.perf_counter() - started
        gbm, gbm_fit = fit_gbm(rows, valid)
        valid[f"linear_{months}"], valid[f"gbm_{months}"] = linear, gbm

        details.append({
            "window_months": months,
            "window": [window_start(months, eval_start).date().isoformat(), (eval_start - pd.Timedelta(days=1)).date().isoformat()],
            "first_training_target_hour": (window_start(months, eval_start) + pd.Timedelta(hours=max(LAGS))).isoformat(),
            "training_hours": int(len(rows)),
            "linear_models_fitted": len(coefficients),
            "roads_without_linear_model": roads - len(coefficients),
            "linear_eligible_hours": int((candidates & linear.notna()).sum()),
            "gbm_eligible_hours": int((candidates & gbm.notna()).sum()),
            "linear_predictions_clipped_to_zero": linear_clipped,
            "linear_fit_seconds_all_roads": round(linear_seconds, 1),
            "gbm": {k: gbm_fit[k] for k in ["boosting_rounds_used", "max_rounds", "early_stopping_used",
                                             "training_hours_used_to_grow_trees", "predictions_clipped_to_zero", "fit_seconds"]},
        })
    common = candidates.copy()
    for months in WINDOW_MONTHS:
        for model in MODELS:
            common &= valid[f"{model}_{months}"].notna()
    valid = valid.rename(columns={"volume": "actual"})
    valid["milestone_hours"] = candidates                    # the 319,248 hours of the linear / gbm milestones
    return valid, common, details


def full_coverage_results(valid: pd.DataFrame) -> list:
    """Each window and model that predicts every milestone hour, scored on all of them."""
    hours = valid[valid.milestone_hours]
    out = []
    for months in WINDOW_MONTHS:
        for model in MODELS:
            column = f"{model}_{months}"
            if hours[column].notna().all():
                out.append({"window_months": months, "model": model, "hours": len(hours),
                            "wape": round(wape(hours.actual, hours[column]), 4), "mae": round(mae(hours.actual, hours[column]), 2)})
    return out


def summarise(valid: pd.DataFrame, common: pd.Series) -> tuple[list, dict, pd.DataFrame]:
    """Overall and per station-direction WAPE and MAE on the common hours."""
    scored = valid[common]
    naive_by_road = scored.groupby(KEY).apply(lambda g: wape(g.actual, g.seasonal_naive), include_groups=False)
    overall, rows = [], []
    for months in WINDOW_MONTHS:
        for model in MODELS:
            column = f"{model}_{months}"
            road_wape = scored.groupby(KEY).apply(lambda g: wape(g.actual, g[column]), include_groups=False)
            overall.append({
                "window_months": months, "model": model,
                "wape": round(wape(scored.actual, scored[column]), 4),
                "mae": round(mae(scored.actual, scored[column]), 2),
                "median_station_direction_wape": round(float(road_wape.median()), 4),
                "worst_station_direction_wape": round(float(road_wape.max()), 4),
                "station_directions_better_than_same_hour_last_week": int((road_wape < naive_by_road).sum()),
            })
            for (station, direction), g in scored.groupby(KEY):
                rows.append({"window_months": months, "model": model, "station_id": station, "direction": direction,
                             "hours": len(g), "mean_hourly_volume": round(g.actual.mean(), 1),
                             "wape": round(wape(g.actual, g[column]), 4), "mae": round(mae(g.actual, g[column]), 2),
                             "wape_same_hour_last_week": round(naive_by_road[(station, direction)], 4)})
    baselines = {m: {"wape": round(wape(scored.actual, scored[m]), 4), "mae": round(mae(scored.actual, scored[m]), 2)}
                 for m in ["seasonal_naive", "historical_average"]}
    return overall, baselines, pd.DataFrame(rows)


def build() -> tuple[dict, pd.DataFrame]:
    stations = candidate_station_ids()
    hourly = load_all(stations, before=TEST_START)
    valid, common, details = run_windows(hourly)
    overall, baselines, by_station = summarise(valid, common)
    scored = valid[common]
    return {
        "generated_by": "python -m pipeline.window_experiment",
        "stage": ("validation only: training-window comparison for linear regression and gradient boosting, single run, "
                  "settings unchanged, nothing tuned. Not the final experiment; no test-period (2025) data was read."),
        "rules": "docs/forecasting_rules.md (section 7)",
        "validation_period": [VALID_START.date().isoformat(), VALID_END.date().isoformat()],
        "window_rule": ("A training row is used only if its target hour and both lag hours are inside the window, "
                        "so the first 7 days of each window give no training rows."),
        "min_linear_training_hours": MIN_LINEAR_TRAINING_HOURS,
        "common_eligible_hours": int(common.sum()),
        "stations_scored": int(scored.station_id.nunique()),
        "station_directions_scored": int(scored.groupby(KEY).ngroups),
        "windows": details,
        "results": overall,
        "milestone_hours": int(valid.milestone_hours.sum()),
        "results_on_all_milestone_hours": full_coverage_results(valid),
        "baselines_on_common_hours": baselines,
    }, by_station


def main() -> None:
    if not vol_files():
        print("TMAS files not found in raw_public/tmas/; skipping the training-window experiment.")
        return
    summary, by_station = build()
    RESULTS_JSON.write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    by_station.to_csv(RESULTS_CSV, index=False)
    print(f"Wrote {RESULTS_JSON.relative_to(PROJECT_ROOT)} and {RESULTS_CSV.relative_to(PROJECT_ROOT)}")
    for r in summary["results"]:
        print(f"{r['window_months']:>2} months {r['model']:<6} WAPE {r['wape']:.4f}  MAE {r['mae']:.2f}")


if __name__ == "__main__":
    main()
