"""Checks for the final 2025 test (pipeline/test_evaluation.py).

Hand-made data for the logic; the saved-results checks need the TMAS files.
"""

import json

import numpy as np
import pandas as pd
import pytest

from pipeline.forecast import wape
from pipeline.test_evaluation import (PRIMARY, PROTOCOL_SHA256, RESULTS_CSV, RESULTS_JSON, TEST_PERIODS, monthly,
                                      protocol_fingerprint, road_bootstrap, without_timings, reproduces)
from pipeline.window_experiment import run_windows, window_start
from tests.conftest import requires_tmas
from tests.test_forecast import hourly


def scored_roads():
    """Three roads, two hours each. Method a is always 10 off, method b always 20 off."""
    rows = []
    for road, actual in (("R1", 100), ("R2", 200), ("R3", 300)):
        for hour in (0, 1):
            rows.append({"station_id": road, "direction": "1", "timestamp": pd.Timestamp(f"2025-01-0{1 + hour}"),
                         "actual": actual, "a": actual + 10, "b": actual - 20, "seasonal_naive": actual})
    return pd.DataFrame(rows)


# ---- Protocol -------------------------------------------------------------------------------------

def test_protocol_file_is_the_frozen_version():
    assert protocol_fingerprint() == PROTOCOL_SHA256


def test_primary_methods_and_periods_match_the_protocol():
    assert PRIMARY == ["seasonal_naive", "historical_average", "linear_12", "gbm_12"]
    assert TEST_PERIODS["train_end"] == pd.Timestamp("2024-12-31")
    assert TEST_PERIODS["eval_start"] == pd.Timestamp("2025-01-01") and TEST_PERIODS["eval_end"] == pd.Timestamp("2025-12-31")


def test_test_windows_end_on_the_last_day_of_2024():
    starts = [window_start(m, TEST_PERIODS["eval_start"]).date().isoformat() for m in (1, 3, 6, 12, 24, 30)]
    assert starts == ["2024-12-01", "2024-10-01", "2024-07-01", "2024-01-01", "2023-01-01", "2022-07-01"]


# ---- Bootstrap and monthly checks ---------------------------------------------------------------------

def test_bootstrap_gap_by_hand():
    # a: total error 60 of 1,200 vehicles = 5%; b: 120 of 1,200 = 10%; gap = -5 points
    result = road_bootstrap(scored_roads(), "a", "b", resamples=200, seed=0)
    assert result["wape_gap_points"] == -5.0
    low, high = result["interval_95_points"]
    assert low <= -5.0 <= high and high < 0
    assert result["verdict"].startswith("lower WAPE")


def test_bootstrap_says_no_clear_difference_when_roads_disagree():
    df = scored_roads()
    df.loc[df.station_id == "R1", "a"] = df.actual - 100            # a is much worse on R1 only
    df.loc[df.station_id != "R1", "a"] = df.actual
    df["b"] = df.actual + np.where(df.station_id == "R1", 0, 40)       # b is worse on R2 and R3
    result = road_bootstrap(df, "a", "b", resamples=500, seed=0)
    assert result["verdict"].startswith("no clear difference")


def test_bootstrap_is_reproducible():
    assert road_bootstrap(scored_roads(), "a", "b", resamples=100) == road_bootstrap(scored_roads(), "a", "b", resamples=100)


def test_monthly_wape_and_wins():
    df = pd.concat([scored_roads().assign(timestamp=pd.Timestamp("2025-01-05")),
                    scored_roads().assign(timestamp=pd.Timestamp("2025-02-05"))])
    df["linear_12"], df["gbm_12"], df["historical_average"] = df.b, df.a, df.actual
    rows, wins = monthly(df, PRIMARY)
    assert [r["month"] for r in rows] == ["2025-01", "2025-02"]
    assert rows[0]["gbm_12"] == round(wape(df.actual[:6], df.a[:6]), 4)
    assert wins["gbm_12 beats linear_12"] == 2


def test_timings_are_ignored_when_checking_reproduction():
    assert without_timings({"x": 1, "fit_seconds": 2.0, "w": [{"predict_seconds": 1, "y": 3}]}) == {"x": 1, "w": [{"y": 3}]}


# ---- The shared pipeline with the test dates ---------------------------------------------------------------

@pytest.fixture(scope="module")
def toy_test_run():
    """Two roads, Jan 2022 - Feb 2025."""
    a = hourly("2022-01-01", "2025-02-28", volume=lambda ts: ts.hour + 1 + (ts.dayofweek == 6), station="A")
    b = hourly("2022-01-01", "2025-02-28", volume=lambda ts: 10 * (ts.hour + 1), station="B")
    return run_windows(pd.concat([a, b], ignore_index=True), TEST_PERIODS)


def test_only_2025_hours_are_evaluated(toy_test_run):
    evaluated, _, _ = toy_test_run
    assert evaluated.timestamp.min() >= pd.Timestamp("2025-01-01")
    assert evaluated.timestamp.max() <= pd.Timestamp("2025-12-31 23:00")


def test_test_period_training_stops_at_the_end_of_2024(toy_test_run):
    _, _, details = toy_test_run
    assert all(d["window"][1] == "2024-12-31" for d in details)
    assert [d["window"][0] for d in details] == ["2024-12-01", "2024-10-01", "2024-07-01", "2024-01-01", "2023-01-01", "2022-07-01"]


def test_refuses_rows_after_2025():
    rows = hourly("2024-11-01", "2026-01-01")
    with pytest.raises(ValueError, match="after the evaluation period"):
        run_windows(rows, TEST_PERIODS)


# ---- Saved results (need the downloaded TMAS files) ------------------------------------------------

@requires_tmas
def test_saved_results_are_consistent():
    summary = json.loads(RESULTS_JSON.read_text())
    by_road = pd.read_csv(RESULTS_CSV, dtype={"station_id": str, "direction": str})
    primary = summary["primary_sample"]
    assert summary["protocol_sha256"] == PROTOCOL_SHA256
    assert primary["hours"] == by_road.hours.sum()
    assert primary["station_directions"] == len(by_road)
    assert primary["hours"] + primary["excluded_eligible_hours_without_a_primary_prediction"] == summary["eligible_hours"]
    assert summary["window_sample"]["hours"] <= summary["eligible_hours"]
    assert set(primary["results"]) == set(PRIMARY)
    assert sum(r["hours"] for r in primary["monthly_wape"]) == primary["hours"]


def test_reproduction_check_is_exact_for_the_main_result_and_allows_rounding_elsewhere():
    saved = json.loads(RESULTS_JSON.read_text())
    rounding = json.loads(RESULTS_JSON.read_text())
    rounding["window_sample"]["results"][0]["mae"] -= 0.01
    assert reproduces(saved, rounding)
    wrong_window = json.loads(RESULTS_JSON.read_text())
    wrong_window["window_sample"]["results"][0]["mae"] *= 1.01
    assert not reproduces(saved, wrong_window)
    wrong_main = json.loads(RESULTS_JSON.read_text())
    wrong_main["primary_sample"]["results"]["gbm_12"]["mae"] += 0.01
    assert not reproduces(saved, wrong_main)
