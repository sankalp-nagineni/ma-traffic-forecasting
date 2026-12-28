"""Checks for the forecasting baselines (pipeline/forecast.py).

Most tests use tiny hand-made hourly tables, so every expected number can be
worked out by hand. The last tests check the saved validation results.
"""

import json

import numpy as np
import pandas as pd
import pytest

from pipeline.forecast import (RESULTS_CSV, RESULTS_JSON, TEST_START, days, drop_outage_days, historical_average,
                               hour_of_week, seasonal_naive, validation_table, wape)
from pipeline.tmas import file_year
from tests.conftest import requires_tmas


def hourly(first_day, last_day, volume=lambda ts: ts.hour + 1, station="A", direction="1"):
    """Every hour from first_day 00:00 to last_day 23:00 for one station-direction."""
    ts = pd.date_range(first_day, pd.Timestamp(last_day) + pd.Timedelta(hours=23), freq="h")
    return pd.DataFrame({"station_id": station, "direction": direction, "timestamp": ts,
                         "volume": [volume(t) for t in ts]})


# ---- WAPE ---------------------------------------------------------------------------

def test_wape_by_hand():
    # errors 2 + 2 + 0 = 4, total actual 60 -> 4 / 60
    assert wape([10, 20, 30], [12, 18, 30]) == pytest.approx(4 / 60)
    assert wape([5, 5], [5, 5]) == 0


def test_wape_weights_busy_hours_more_than_quiet_ones():
    # The same 50% miss costs more in a busy hour: (1 + 100) / (2 + 200)
    assert wape([2, 200], [1, 100]) == pytest.approx(0.5)
    assert wape([2, 200], [1, 200]) == pytest.approx(1 / 202)


@pytest.mark.parametrize("actual, predicted", [([], []), ([1, 2], [1]), ([1, np.nan], [1, 1]), ([1, 1], [1, np.nan]), ([0, 0], [1, 1])])
def test_wape_refuses_bad_input(actual, predicted):
    with pytest.raises(ValueError):
        wape(actual, predicted)


# ---- Time helpers and boundaries -------------------------------------------------------

def test_hour_of_week():
    ts = pd.Series(pd.to_datetime(["2024-07-01 00:00", "2024-07-01 08:00", "2024-07-07 23:00"]))   # Mon, Mon, Sun
    assert hour_of_week(ts).tolist() == [0, 8, 167]


def test_days_includes_the_whole_last_day_and_nothing_after():
    rows = hourly("2024-06-29", "2024-07-02")
    june = days(rows, "2024-06-29", "2024-06-30")
    assert june.timestamp.min() == pd.Timestamp("2024-06-29 00:00")
    assert june.timestamp.max() == pd.Timestamp("2024-06-30 23:00")
    assert len(june) == 48


# ---- Rules ------------------------------------------------------------------------

def test_all_zero_day_is_removed_but_single_zero_hours_are_kept():
    rows = hourly("2024-07-01", "2024-07-02", volume=lambda ts: 0 if ts.day == 1 or ts.hour == 3 else 10)
    kept = drop_outage_days(rows)
    assert kept.timestamp.dt.day.unique().tolist() == [2]            # 1 July (all zero) is gone
    assert len(kept) == 24 and (kept.volume == 0).sum() == 1          # 2 July keeps its single zero hour


# ---- Baselines --------------------------------------------------------------------------

def test_seasonal_naive_uses_exactly_168_hours_earlier():
    history = hourly("2024-06-24", "2024-07-01", volume=lambda ts: ts.day * 100 + ts.hour)
    targets = days(history, "2024-07-01", "2024-07-01")
    predicted = seasonal_naive(history, targets)
    assert predicted.tolist() == [2400 + h for h in range(24)]       # 24 June, same hours


def test_seasonal_naive_leaves_a_missing_lag_missing():
    history = hourly("2024-06-24", "2024-07-01")
    history = history[history.timestamp.dt.day != 24]                 # last week's day is missing
    targets = days(history, "2024-07-01", "2024-07-01")
    assert seasonal_naive(history, targets).isna().all()


def test_seasonal_naive_does_not_mix_stations_or_directions():
    history = pd.concat([hourly("2024-06-24", "2024-07-01", volume=lambda ts: 1, direction="1"),
                         hourly("2024-06-24", "2024-07-01", volume=lambda ts: 9, direction="5")])
    targets = days(history, "2024-07-01", "2024-07-01")
    predicted = seasonal_naive(history, targets)
    assert predicted[targets.direction == "1"].eq(1).all() and predicted[targets.direction == "5"].eq(9).all()


def test_historical_average_uses_only_the_training_rows_it_is_given():
    # Two training Mondays at 08:00 (10 and 20), then a validation Monday at 08:00 with 1000
    train = hourly("2024-06-17", "2024-06-24", volume=lambda ts: 10 if ts.day == 17 else 20)
    targets = hourly("2024-07-01", "2024-07-01", volume=lambda ts: 1000)
    predicted = historical_average(train, targets)
    assert predicted.iloc[8] == pytest.approx(15)                    # (10 + 20) / 2; the 1000 is not used


def test_historical_average_is_missing_without_training_data():
    train = hourly("2024-06-17", "2024-06-17")                         # a Monday only
    targets = hourly("2024-07-02", "2024-07-02")                       # a Tuesday
    assert historical_average(train, targets).isna().all()


# ---- The validation run ---------------------------------------------------------------------

@pytest.fixture
def toy_station():
    """June-July 2024 with 3 July missing and 4 July all zero (an outage)."""
    rows = hourly("2024-06-01", "2024-07-31")
    rows = rows[rows.timestamp.dt.floor("D") != pd.Timestamp("2024-07-03")]
    rows.loc[rows.timestamp.dt.floor("D") == pd.Timestamp("2024-07-04"), "volume"] = 0
    return rows


def test_validation_counts_every_exclusion(toy_station):
    eligible, counts = validation_table(toy_station)
    assert counts["validation_hours_counted"] == 30 * 24             # 31 July days, one missing
    assert counts["removed_outage_day_hours"] == 24                  # 4 July
    assert counts["excluded_missing_lag_168"] == 48                  # 10 July (lag on 3 July) and 11 July (lag on 4 July)
    assert counts["excluded_missing_training_average"] == 0
    assert counts["eligible_hours"] == 720 - 24 - 48 == len(eligible)


def test_both_baselines_are_scored_on_the_same_hours(toy_station):
    eligible, _ = validation_table(toy_station)
    assert eligible[["actual", "seasonal_naive", "historical_average"]].notna().all().all()
    excluded_days = {pd.Timestamp("2024-07-04"), pd.Timestamp("2024-07-10"), pd.Timestamp("2024-07-11")}
    assert excluded_days.isdisjoint(set(eligible.timestamp.dt.floor("D")))


def test_only_validation_hours_are_scored(toy_station):
    eligible, _ = validation_table(toy_station)
    assert eligible.timestamp.min() >= pd.Timestamp("2024-07-01")
    assert eligible.timestamp.max() < pd.Timestamp("2025-01-01")


def test_validation_refuses_test_period_rows(toy_station):
    with pytest.raises(ValueError, match="test-period"):
        validation_table(pd.concat([toy_station, hourly("2025-01-01", "2025-01-01")]))


def test_file_year():
    from pathlib import Path
    assert file_year(Path("MA_Sep_2025 (TMAS).VOL")) == 2025
    assert file_year(Path("MA_APR_2022 (TMAS).VOL")) == 2022


# ---- Saved results (need the downloaded TMAS files) ---------------------------------------------

@requires_tmas
def test_loader_never_returns_test_period_rows():
    from pipeline.tmas import load_all
    rows = load_all(["003991"], before=TEST_START)
    assert rows.timestamp.max() < TEST_START


@requires_tmas
def test_saved_results_add_up():
    summary = json.loads(RESULTS_JSON.read_text())
    by_station = pd.read_csv(RESULTS_CSV, dtype={"station_id": str, "direction": str})
    excluded = (summary["excluded_missing_lag_168"] + summary["excluded_missing_training_average"]
                - summary["excluded_both_missing"])
    assert (summary["validation_hours_counted"] - summary["removed_outage_day_hours"] - excluded
            == summary["eligible_hours"] == by_station.eligible_hours.sum())
    assert summary["station_directions_scored"] == len(by_station)
    assert summary["stations_scored"] == by_station.station_id.nunique() <= summary["candidate_stations"]
    assert summary["validation_period"] == ["2024-07-01", "2024-12-31"]
    assert summary["training_period"][1] == "2024-06-30"
    assert set(summary["wape"]) == {"seasonal_naive", "historical_average"}
