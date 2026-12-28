"""Checks for the linear regression milestone (pipeline/linear_model.py).

Tiny hand-made hourly tables, so expected values can be worked out by hand. The
`hourly` helper and the June-July toy station come from tests/test_forecast.py.
"""

import json

import numpy as np
import pandas as pd
import pytest

from pipeline.forecast import days, mae, validation_table
from pipeline.linear_model import RESULTS_CSV, RESULTS_JSON, comparison_table, features, make_model
from tests.conftest import requires_tmas
from tests.test_forecast import hourly


@pytest.fixture
def toy_station():
    """1 June - 31 July 2024 with 3 July missing and 4 July all zero (an outage)."""
    rows = hourly("2024-06-01", "2024-07-31")
    rows = rows[rows.timestamp.dt.floor("D") != pd.Timestamp("2024-07-03")]
    rows.loc[rows.timestamp.dt.floor("D") == pd.Timestamp("2024-07-04"), "volume"] = 0
    return rows


# ---- MAE ----------------------------------------------------------------------------------

def test_mae_by_hand():
    assert mae([10, 20, 30], [12, 18, 30]) == pytest.approx(4 / 3)       # (2 + 2 + 0) / 3 hours
    with pytest.raises(ValueError):
        mae([1, np.nan], [1, 1])
    with pytest.raises(ValueError):
        mae([], [])


# ---- Features ------------------------------------------------------------------------------

def test_hour_and_weekday_features():
    targets = hourly("2024-07-01", "2024-07-07")                       # Monday to Sunday
    X = features(targets, targets)
    assert X.hour.tolist()[:3] == [0, 1, 2] and X.hour.max() == 23
    assert X.weekday.tolist()[0] == 0 and X.weekday.tolist()[-1] == 6     # Monday 0 ... Sunday 6


def test_one_hot_encoding_has_one_column_per_hour_and_weekday_minus_one():
    rows = hourly("2024-06-01", "2024-06-30")
    model = make_model().fit(features(rows, rows).dropna(), rows.volume[features(rows, rows).dropna().index])
    names = list(model[0].get_feature_names_out())
    assert len(names) == 23 + 6 + 2
    assert "remainder__lag_24" in names and "remainder__lag_168" in names


def test_lags_are_exactly_24_and_168_hours_earlier():
    history = hourly("2024-06-24", "2024-07-01", volume=lambda ts: ts.day * 100 + ts.hour)
    targets = days(history, "2024-07-01", "2024-07-01")
    X = features(history, targets)
    assert X.lag_24.tolist() == [3000 + h for h in range(24)]           # 30 June, same hour
    assert X.lag_168.tolist() == [2400 + h for h in range(24)]          # 24 June, same hour


def test_lags_never_cross_station_or_direction():
    history = pd.concat([hourly("2024-06-24", "2024-07-01", volume=lambda ts: 1, station="A", direction="1"),
                         hourly("2024-06-24", "2024-07-01", volume=lambda ts: 2, station="A", direction="5"),
                         hourly("2024-06-24", "2024-07-01", volume=lambda ts: 3, station="B", direction="1")])
    targets = days(history, "2024-07-01", "2024-07-01")
    X = features(history, targets)
    expected = targets.station_id.map({"A": 0, "B": 2}) + targets.direction.map({"1": 1, "5": 2})
    assert (X.lag_24 == expected).all() and (X.lag_168 == expected).all()


def test_missing_lag_stays_missing_instead_of_borrowing_an_older_count():
    history = hourly("2024-06-24", "2024-07-01")
    history = history[history.timestamp.dt.floor("D") != pd.Timestamp("2024-06-30")]
    X = features(history, days(history, "2024-07-01", "2024-07-01"))
    assert X.lag_24.isna().all() and X.lag_168.notna().all()


def test_no_feature_uses_anything_recorded_within_24_hours_of_the_target():
    history = hourly("2024-06-24", "2024-07-01", volume=lambda ts: ts.day * 100 + ts.hour)
    targets = days(history, "2024-07-01", "2024-07-01")
    full = features(history, targets)
    for i, ts in targets.timestamp.items():
        older = history[history.timestamp <= ts - pd.Timedelta(hours=24)]    # only what was known 24 hours ahead
        assert features(older, targets.loc[[i]]).loc[i].equals(full.loc[i])


# ---- Fit and compare ---------------------------------------------------------------------------

def test_all_three_methods_score_the_same_hours(toy_station):
    scored, counts, _ = comparison_table(toy_station)
    assert scored[["actual", "seasonal_naive", "historical_average", "linear"]].notna().all().all()
    assert counts["common_eligible_hours"] == len(scored)


def test_common_hours_are_the_baseline_hours_minus_missing_lag_24(toy_station):
    baseline_hours, _ = validation_table(toy_station)
    scored, counts, _ = comparison_table(toy_station)
    assert counts["baseline_eligible_hours"] == len(baseline_hours) == 648
    # 5 July has no lag 24 (4 July was an outage); 4 July itself and 10-11 July are already out
    assert counts["excluded_missing_lag_24"] == 24
    assert len(scored) == 648 - 24
    assert set(scored.timestamp) <= set(baseline_hours.timestamp)


def test_only_validation_hours_are_scored(toy_station):
    scored, _, _ = comparison_table(toy_station)
    assert scored.timestamp.min() >= pd.Timestamp("2024-07-01")
    assert scored.timestamp.max() <= pd.Timestamp("2024-12-31 23:00")


def test_validation_counts_do_not_change_the_fit(toy_station):
    # Make the last validation day 100 times busier. The fit uses training hours only and
    # 31 July's lags come from earlier days, so its predictions must not change.
    busier = toy_station.copy()
    last_day = busier.timestamp.dt.floor("D") == pd.Timestamp("2024-07-31")
    busier.loc[last_day, "volume"] *= 100
    before, _, _ = comparison_table(toy_station)
    after, _, _ = comparison_table(busier)
    pick = lambda t: t[t.timestamp.dt.floor("D") == pd.Timestamp("2024-07-31")].linear.to_numpy()
    assert np.allclose(pick(before), pick(after))


def test_a_pattern_the_features_can_describe_is_learned_exactly():
    # volume = hour + 1 on every day: the hour columns alone describe it, so the error is zero
    scored, _, _ = comparison_table(hourly("2024-06-01", "2024-07-31"))
    assert np.allclose(scored.linear, scored.actual)


def test_refuses_test_period_rows(toy_station):
    with pytest.raises(ValueError, match="test-period"):
        comparison_table(pd.concat([toy_station, hourly("2025-01-01", "2025-01-01")]))


# ---- Saved results (need the downloaded TMAS files) ------------------------------------------------

@requires_tmas
def test_saved_results_add_up():
    summary = json.loads(RESULTS_JSON.read_text())
    by_station = pd.read_csv(RESULTS_CSV, dtype={"station_id": str, "direction": str})
    milestone_1 = json.loads((RESULTS_JSON.parent / "forecast_validation.json").read_text())
    assert summary["baseline_eligible_hours"] == milestone_1["eligible_hours"]
    assert (summary["baseline_eligible_hours"] - summary["excluded_missing_lag_24"] - summary["excluded_no_linear_model"]
            == summary["common_eligible_hours"] == by_station.hours.sum())
    assert summary["station_directions_scored"] == len(by_station) == summary["by_station_direction"]["station_directions"]
    assert summary["validation_period"] == ["2024-07-01", "2024-12-31"]
    assert set(summary["overall"]) == {"seasonal_naive", "historical_average", "linear"}
