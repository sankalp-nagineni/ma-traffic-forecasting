"""Checks for the training-window experiment (pipeline/window_experiment.py).

Tiny hand-made hourly tables (helpers from tests/test_forecast.py). The toy data
runs 2022-01-01 .. 2024-07-31 so every window, including 30 months, has rows.
"""

import json

import numpy as np
import pandas as pd
import pytest

from pipeline.gbm_model import comparison_table as gbm_table
from pipeline.linear_model import FEATURES, features, prepare
from pipeline.window_experiment import (MIN_LINEAR_TRAINING_HOURS, RESULTS_CSV, RESULTS_JSON, WINDOW_MONTHS, run_windows,
                                        summarise, window_rows, window_start)
from tests.conftest import requires_tmas
from tests.test_forecast import hourly


@pytest.fixture(scope="module")
def toy():
    """Two roads, Jan 2022 - Jul 2024. Road B has no counts in June 2024, so its 1-month window is empty."""
    a = hourly("2022-01-01", "2024-07-31", volume=lambda ts: ts.hour + 1 + (ts.dayofweek == 6), station="A")
    b = hourly("2022-01-01", "2024-07-31", volume=lambda ts: 10 * (ts.hour + 1), station="B")
    b = b[(b.timestamp < "2024-06-01") | (b.timestamp >= "2024-07-01")]
    return pd.concat([a, b], ignore_index=True)


@pytest.fixture(scope="module")
def runs(toy):
    return run_windows(toy)


# ---- Window boundaries ---------------------------------------------------------------------------

def test_window_starts():
    assert [window_start(m).date().isoformat() for m in WINDOW_MONTHS] == [
        "2024-06-01", "2024-04-01", "2024-01-01", "2023-07-01", "2022-07-01", "2022-01-01"]
    with pytest.raises(ValueError):
        window_start(31)                                                     # would start before the data


def test_window_rows_keep_target_and_both_lags_inside_the_window(toy):
    train_rows, _ = prepare(toy)
    for months in WINDOW_MONTHS:
        rows = window_rows(train_rows, months)
        start = window_start(months)
        assert rows.timestamp.min() >= start + pd.Timedelta(hours=168)     # so the lag-168 hour is >= start
        assert rows.timestamp.max() <= pd.Timestamp("2024-06-30 23:00")


def test_strict_rule_equals_rebuilding_features_from_the_window_alone(toy):
    # Filtering the shared rows must give exactly what you would get from a town that only has the window's counts.
    train_rows, _ = prepare(toy)
    start = window_start(1)
    only = toy[(toy.timestamp >= start) & (toy.timestamp < "2024-07-01")]
    rebuilt = pd.concat([only, features(only, only)], axis=1).dropna(subset=["lag_24", "lag_168"])
    filtered = window_rows(train_rows, 1)
    key = ["station_id", "direction", "timestamp"]
    assert filtered[key + FEATURES + ["volume"]].reset_index(drop=True).equals(
        rebuilt[key + FEATURES + ["volume"]].reset_index(drop=True))


# ---- Same hours, missing data -----------------------------------------------------------------------

def test_road_without_enough_window_data_gets_no_linear_model_and_is_counted(runs):
    valid, _, details = runs
    one_month = details[0]
    assert one_month["window_months"] == 1
    assert one_month["linear_models_fitted"] == 1 and one_month["roads_without_linear_model"] == 1
    assert valid.loc[valid.station_id == "B", "linear_1"].isna().all()
    assert one_month["gbm_eligible_hours"] > one_month["linear_eligible_hours"]     # the shared model still predicts B


def test_common_hours_are_predicted_by_every_window_and_model(runs):
    valid, common, _ = runs
    columns = [f"{m}_{w}" for w in WINDOW_MONTHS for m in ["linear", "gbm"]]
    assert valid.loc[common, columns + ["actual", "seasonal_naive", "historical_average"]].notna().all().all()
    assert set(valid.loc[common, "station_id"]) == {"A"}                     # B drops out because its 1-month linear fit is missing


def test_full_coverage_table_skips_windows_that_miss_hours(runs):
    from pipeline.window_experiment import full_coverage_results
    valid, _, _ = runs
    covered = {(r["window_months"], r["model"]) for r in full_coverage_results(valid)}
    assert (1, "linear") not in covered and (1, "gbm") in covered and (30, "linear") in covered


def test_validation_features_do_not_depend_on_the_window(runs):
    valid, common, _ = runs
    # one set of lag columns serves every window; only the prediction columns differ
    assert [c for c in valid.columns if c.startswith("lag_")] == ["lag_24", "lag_168"]


def test_minimum_training_hours_is_one_week():
    assert MIN_LINEAR_TRAINING_HOURS == 168


# ---- Consistency with the earlier milestones, leakage, dates ------------------------------------------

def test_30_month_window_reproduces_the_earlier_models(toy, runs):
    valid, _, _ = runs
    earlier, _ = gbm_table(toy)                                             # earlier milestone (linear + gbm, 30 months)
    key = ["station_id", "direction", "timestamp"]
    merged = earlier[key + ["linear", "gbm"]].merge(valid[key + ["linear_30", "gbm_30"]], on=key)
    assert len(merged) == len(earlier)
    assert np.allclose(merged.linear, merged.linear_30) and np.allclose(merged.gbm, merged.gbm_30)


def test_only_validation_hours_are_scored(runs):
    valid, common, _ = runs
    assert valid.loc[common, "timestamp"].min() >= pd.Timestamp("2024-07-01")
    assert valid.loc[common, "timestamp"].max() <= pd.Timestamp("2024-12-31 23:00")


def test_validation_counts_do_not_change_any_window_fit(toy, runs):
    busier = toy.copy()
    busier.loc[busier.timestamp.dt.floor("D") == pd.Timestamp("2024-07-31"), "volume"] *= 100
    again, _, _ = run_windows(busier)
    before, _, _ = runs
    day = lambda t: t[t.timestamp.dt.floor("D") == pd.Timestamp("2024-07-31")]
    for column in [f"{m}_{w}" for w in WINDOW_MONTHS for m in ["linear", "gbm"]]:
        assert np.allclose(day(before)[column], day(again)[column], equal_nan=True)


def test_refuses_test_period_rows(toy):
    with pytest.raises(ValueError, match="test-period"):
        run_windows(pd.concat([toy, hourly("2025-01-01", "2025-01-01")]))


def test_summary_metrics_match_a_hand_calculation(runs):
    valid, common, _ = runs
    overall, _, by_station = summarise(valid, common)
    scored = valid[common]
    row = next(r for r in overall if r["window_months"] == 6 and r["model"] == "linear")
    errors = (scored.actual - scored.linear_6).abs()
    assert row["wape"] == round(errors.sum() / scored.actual.sum(), 4)
    assert row["mae"] == round(errors.mean(), 2)
    assert len(by_station) == len(WINDOW_MONTHS) * 2 * scored.groupby(["station_id", "direction"]).ngroups


# ---- Saved results (need the downloaded TMAS files) ------------------------------------------------

@requires_tmas
def test_saved_30_month_results_equal_the_earlier_milestones():
    summary = json.loads(RESULTS_JSON.read_text())
    gbm = json.loads((RESULTS_JSON.parent / "forecast_validation_gbm.json").read_text())
    by_station = pd.read_csv(RESULTS_CSV, dtype={"station_id": str, "direction": str})
    assert summary["milestone_hours"] == gbm["common_eligible_hours"]
    for model in ["linear", "gbm"]:                                          # same hours -> exactly the earlier scores
        row = next(r for r in summary["results_on_all_milestone_hours"] if r["window_months"] == 30 and r["model"] == model)
        assert row["hours"] == gbm["common_eligible_hours"]
        assert {"wape": row["wape"], "mae": row["mae"]} == gbm["overall"][model]
    assert summary["common_eligible_hours"] <= summary["milestone_hours"]
    for window in summary["windows"]:
        assert window["gbm_eligible_hours"] >= summary["common_eligible_hours"]
        assert window["linear_eligible_hours"] >= summary["common_eligible_hours"]
    assert by_station.groupby(["window_months", "model"]).hours.sum().eq(summary["common_eligible_hours"]).all()
    assert [w["window_months"] for w in summary["windows"]] == WINDOW_MONTHS
