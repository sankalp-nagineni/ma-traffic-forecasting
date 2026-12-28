"""Checks for the short-count experiment (pipeline/short_count.py, rules in docs/short_count_rules.md).

The synthetic tests prove the rules: complete count days only, leave-one-station-out
factors, and the factor arithmetic. The saved-results tests run without the TMAS files.
"""

import json

import pandas as pd
import pytest

from pipeline.short_count import (COUNT_DAYS, RESULTS_JSON, RESULTS_MD, add_calendar, count_profiles,
                                  factor_table, factors_without, to_markdown)
from tests.conftest import requires_tmas


@pytest.fixture(scope="module")
def results():
    return json.loads(RESULTS_JSON.read_text())


def toy(station, direction, days, volume_per_hour, hours=range(24)):
    rows = [{"station_id": station, "direction": direction, "timestamp": pd.Timestamp(d) + pd.Timedelta(hours=h),
             "volume": volume_per_hour} for d in days for h in hours]
    return add_calendar(pd.DataFrame(rows))


def test_profile_needs_both_count_days_complete():
    full = toy("S1", "1", COUNT_DAYS, 10)
    partial = pd.concat([toy("S2", "1", COUNT_DAYS[:1], 10), toy("S2", "1", COUNT_DAYS[1:], 10, hours=range(23))])
    profiles = count_profiles(pd.concat([full, partial]))
    assert set(profiles.station_id) == {"S1"}
    assert len(profiles) == 24 and (profiles.profile == 10).all()


def test_factor_is_month_volume_over_count_volume_without_the_target_station():
    # S1: count days 10/h, a January 2022 Monday 5/h (factor 0.5). S2: count days 10/h, January Monday 20/h (factor 2).
    jan_monday = ["2022-01-03"]
    data = pd.concat([toy("S1", "1", COUNT_DAYS, 10), toy("S1", "1", jan_monday, 5),
                      toy("S2", "1", COUNT_DAYS, 10), toy("S2", "1", jan_monday, 20)])
    table = factor_table(data, count_profiles(data))
    f_for_s1 = factors_without(table, "S1").set_index(["month", "weekday"]).factor
    f_for_s2 = factors_without(table, "S2").set_index(["month", "weekday"]).factor
    assert f_for_s1[(1, 0)] == pytest.approx(2.0)          # only S2 counts when predicting S1
    assert f_for_s2[(1, 0)] == pytest.approx(0.5)


def test_both_directions_of_the_target_station_are_left_out():
    jan_monday = ["2022-01-03"]
    data = pd.concat([toy("S1", "1", COUNT_DAYS, 10), toy("S1", "1", jan_monday, 5),
                      toy("S1", "5", COUNT_DAYS, 10), toy("S1", "5", jan_monday, 50),
                      toy("S2", "1", COUNT_DAYS, 10), toy("S2", "1", jan_monday, 20)])
    table = factor_table(data, count_profiles(data))
    assert factors_without(table, "S1").set_index(["month", "weekday"]).factor[(1, 0)] == pytest.approx(2.0)


def test_saved_markdown_matches_the_results(results):
    assert RESULTS_MD.read_text() == to_markdown(results)


def test_results_are_labelled_as_other_roads_and_skip_2025(results):
    assert "not Hayden Rowe" in results["what"]
    assert results["scored_period"] == ["2023-01-01", "2024-12-31"]
    assert results["count_days"] == ["2022-09-20", "2022-09-21"]


def test_every_method_is_scored_on_the_same_hours(results):
    assert results["scored_hours"] > 0
    assert results["scored_hours"] == (results["weekday_hours_in_period"] - results["excluded_no_complete_count_days"]
                                       - results["excluded_no_factor"] - results["excluded_no_own_history"])


@requires_tmas
def test_a_fresh_run_reproduces_the_saved_results(results):
    from pipeline.short_count import build
    fresh, _ = build()
    assert json.loads(json.dumps(fresh)) == results
