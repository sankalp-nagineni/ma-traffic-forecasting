"""Checks for the gradient-boosting milestone (pipeline/gbm_model.py).

Tiny hand-made hourly tables (helpers from tests/test_forecast.py). The toy data
has fewer than 10,000 rows, so the model's early stopping is off here.
"""

import json

import numpy as np
import pandas as pd
import pytest

from pipeline.forecast import mae, wape
from pipeline.gbm_model import RESULTS_CSV, RESULTS_JSON, comparison_table, fit_gbm, make_model
from pipeline.linear_model import FEATURES, comparison_table as linear_table, prepare
from tests.conftest import requires_tmas
from tests.test_forecast import hourly


@pytest.fixture
def toy_stations():
    """Two stations, June-July 2024; station A misses 3 July and has an outage on 4 July."""
    a = hourly("2024-06-01", "2024-07-31", volume=lambda ts: ts.hour + 1, station="A")
    a = a[a.timestamp.dt.floor("D") != pd.Timestamp("2024-07-03")]
    a.loc[a.timestamp.dt.floor("D") == pd.Timestamp("2024-07-04"), "volume"] = 0
    b = hourly("2024-06-01", "2024-07-31", volume=lambda ts: 10 * (ts.hour + 1) + ts.dayofweek, station="B")
    return pd.concat([a, b], ignore_index=True)


def test_model_settings_are_the_reproducible_defaults():
    model = make_model()
    assert model.random_state == 0
    assert model.get_params() == {**model.get_params(), "loss": "squared_error", "learning_rate": 0.1, "max_iter": 100}


def test_uses_the_same_four_features_as_the_linear_model(toy_stations):
    train_rows, _ = prepare(toy_stations)
    assert FEATURES == ["lag_24", "lag_168", "hour", "weekday"]
    assert train_rows[FEATURES].notna().all().all()                        # incomplete-lag rows are not trained on


def test_same_hours_as_the_linear_model(toy_stations):
    scored, counts = comparison_table(toy_stations)
    linear_scored, _, _ = linear_table(toy_stations)
    key = ["station_id", "direction", "timestamp"]
    assert scored[key].equals(linear_scored[key])
    assert counts["excluded_no_gbm_prediction"] == 0
    assert scored[["actual", "seasonal_naive", "historical_average", "linear", "gbm"]].notna().all().all()
    assert np.allclose(scored.linear, linear_scored.linear)               # the linear predictions are unchanged


def test_missing_data_rows_are_not_scored(toy_stations):
    scored, _ = comparison_table(toy_stations)
    a_days = set(scored[scored.station_id == "A"].timestamp.dt.floor("D"))
    for day in ["2024-07-03", "2024-07-04", "2024-07-05", "2024-07-10", "2024-07-11"]:   # missing, outage, no lag 24, no lag 168 (x2)
        assert pd.Timestamp(day) not in a_days


def test_only_validation_hours_are_scored(toy_stations):
    scored, _ = comparison_table(toy_stations)
    assert scored.timestamp.min() >= pd.Timestamp("2024-07-01")
    assert scored.timestamp.max() <= pd.Timestamp("2024-12-31 23:00")


def test_validation_counts_do_not_change_the_fit(toy_stations):
    # A much busier last validation day cannot change predictions for that day:
    # the model is fitted on training hours and the day's lags come from earlier days.
    busier = toy_stations.copy()
    busier.loc[busier.timestamp.dt.floor("D") == pd.Timestamp("2024-07-31"), "volume"] *= 100
    pick = lambda t: t[t.timestamp.dt.floor("D") == pd.Timestamp("2024-07-31")].gbm.to_numpy()
    assert np.allclose(pick(comparison_table(toy_stations)[0]), pick(comparison_table(busier)[0]))


def test_refuses_test_period_rows(toy_stations):
    with pytest.raises(ValueError, match="test-period"):
        comparison_table(pd.concat([toy_stations, hourly("2025-01-01", "2025-01-01")]))


def test_same_result_every_run(toy_stations):
    first, _ = comparison_table(toy_stations)
    second, _ = comparison_table(toy_stations)
    assert np.array_equal(first.gbm.to_numpy(), second.gbm.to_numpy())


def test_predictions_are_never_negative():
    train_rows = pd.DataFrame({"lag_24": [0, 0, 100, 100] * 50, "lag_168": [0, 0, 100, 100] * 50,
                               "hour": [3, 3, 8, 8] * 50, "weekday": [0] * 200, "volume": [0, 0, 100, 100] * 50})
    valid = pd.DataFrame({"lag_24": [0.0], "lag_168": [0.0], "hour": [3], "weekday": [0]})
    predicted, fit = fit_gbm(train_rows, valid)
    assert predicted.iloc[0] >= 0 and fit["boosting_rounds_used"] >= 1


def test_metrics_in_the_summary_match_a_hand_calculation(toy_stations):
    from pipeline.linear_model import summarise
    scored, _ = comparison_table(toy_stations)
    overall, by_station = summarise(scored, ["linear", "gbm"])
    errors = (scored.actual - scored.gbm).abs()
    assert overall["gbm"]["wape"] == round(errors.sum() / scored.actual.sum(), 4) == round(wape(scored.actual, scored.gbm), 4)
    assert overall["gbm"]["mae"] == round(errors.mean(), 2) == round(mae(scored.actual, scored.gbm), 2)
    assert by_station.hours.sum() == len(scored)


# ---- Saved results (need the downloaded TMAS files) ------------------------------------------------

@requires_tmas
def test_saved_results_match_the_linear_milestone():
    summary = json.loads(RESULTS_JSON.read_text())
    linear = json.loads((RESULTS_JSON.parent / "forecast_validation_linear.json").read_text())
    by_station = pd.read_csv(RESULTS_CSV, dtype={"station_id": str, "direction": str})
    assert summary["common_eligible_hours"] == linear["common_eligible_hours"] == by_station.hours.sum()
    assert summary["training_hours_used"] == linear["training_hours_used"]
    for method in ["seasonal_naive", "historical_average", "linear"]:          # same hours -> same scores
        assert summary["overall"][method] == linear["overall"][method]
    assert summary["station_directions_scored"] == len(by_station) == 78
    gbm = summary["gbm"]
    assert gbm["training_hours_used_to_grow_trees"] + gbm["training_hours_held_out_for_early_stopping"] == summary["training_hours_used"]
    assert 1 <= gbm["boosting_rounds_used"] <= gbm["max_rounds"]
    assert summary["validation_period"] == ["2024-07-01", "2024-12-31"]
