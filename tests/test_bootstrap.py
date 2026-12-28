"""Checks for the station bootstrap (pipeline/bootstrap.py) and where it is used.

The key property: a station's two directions are one unit. Copying every road's
direction 1 into a fake direction 5 adds no new evidence, so it must not narrow the
station interval, while the old station-direction bootstrap is fooled by it.
"""

import json

import numpy as np
import pandas as pd
import pytest

from pipeline.bootstrap import resampled_gap, station_bootstrap
from pipeline.forecast import KEY
from pipeline.paths import PROJECT_ROOT
from pipeline.test_evaluation import RESULTS_JSON as TEST_2025_JSON
from pipeline.test_evaluation import road_bootstrap
from tests.conftest import requires_tmas

SUPERSEDED = PROJECT_ROOT / "datasets" / "superseded" / "2026-10-24_station_direction_bootstrap"


def stations(n=12, directions=("1",), seed=1):
    """n stations, 30 hours each; method a is a little better than b on average, by road-specific amounts."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n):
        shift = rng.normal(0, 15)
        for h in range(30):
            actual = int(rng.integers(50, 500))
            a, b = actual + rng.normal(shift, 20), actual + rng.normal(5, 20)
            rows += [{"station_id": f"S{s:02d}", "direction": d, "timestamp": h, "actual": actual, "a": a, "b": b}
                     for d in directions]
    return pd.DataFrame(rows)


def width(result):
    low, high = result["interval_95_points"]
    return high - low


def test_station_direction_version_reproduces_the_frozen_road_bootstrap():
    df = stations(directions=("1", "5"))
    old, new = road_bootstrap(df, "a", "b"), resampled_gap(df, "a", "b", KEY)
    assert {k: new[k] for k in old} == old
    assert new["unit"] == "station-direction" and new["units"] == 24


def test_a_duplicated_direction_does_not_narrow_the_station_interval():
    one, two = stations(directions=("1",)), stations(directions=("1", "5"))
    assert station_bootstrap(two, "a", "b") == station_bootstrap(one, "a", "b")
    # The station-direction bootstrap counts each copy as a new road: about 1/sqrt(2) as wide.
    ratio = width(road_bootstrap(two, "a", "b")) / width(road_bootstrap(one, "a", "b"))
    assert ratio == pytest.approx(1 / np.sqrt(2), abs=0.12)


def test_with_one_direction_per_station_both_units_agree():
    df = stations(directions=("1",))
    new, old = station_bootstrap(df, "a", "b"), road_bootstrap(df, "a", "b")
    assert new["interval_95_points"] == old["interval_95_points"] and new["unit"] == "station"


def test_gap_and_verdict_by_hand():
    # Every hour: a is 10 off, b is 20 off; the gap is -10 points on 100-vehicle hours whatever is drawn.
    df = pd.DataFrame([{"station_id": f"S{s}", "direction": d, "timestamp": h, "actual": 100, "a": 110, "b": 80}
                       for s in range(5) for d in ("1", "5") for h in range(3)])
    r = station_bootstrap(df, "a", "b", resamples=200)
    assert r["wape_gap_points"] == -10.0 and r["interval_95_points"] == [-10.0, -10.0]
    assert r["verdict"].startswith("lower WAPE") and r["units"] == 5


def test_station_bootstrap_is_reproducible():
    df = stations(directions=("1", "5"))
    assert station_bootstrap(df, "a", "b", seed=3) == station_bootstrap(df, "a", "b", seed=3)


# ---- Short-count experiment: decisions from stations, originals preserved ----------------------------

@pytest.fixture(scope="module")
def short_count():
    return json.loads((PROJECT_ROOT / "datasets" / "short_count_results.json").read_text())


def test_short_count_decides_with_whole_stations(short_count):
    assert short_count["bootstrap"]["unit_for_decisions"] == "station"
    assert {b["unit"] for b in short_count["station_bootstrap"]} == {"station"}
    assert {b["units"] for b in short_count["station_bootstrap"]} == {short_count["stations_scored"]}


def test_short_count_still_reports_the_original_intervals_exactly(short_count):
    original = json.loads((SUPERSEDED / "short_count_results.json").read_text())["road_bootstrap"]
    recomputed = [{k: b[k] for k in original[0]} for b in short_count["station_direction_bootstrap_superseded"]]
    assert recomputed == original


def test_short_count_scores_did_not_change(short_count):
    original = json.loads((SUPERSEDED / "short_count_results.json").read_text())
    for key in ("overall", "by_year", "by_month", "station_directions", "scored_hours"):
        assert short_count[key] == original[key], key


# ---- 2025 test: frozen record untouched, reanalysis alongside ---------------------------------------

@pytest.fixture(scope="module")
def reanalysis():
    return json.loads((PROJECT_ROOT / "datasets" / "forecast_test_2025_station_bootstrap.json").read_text())


def test_frozen_2025_record_still_uses_station_directions():
    saved = json.loads(TEST_2025_JSON.read_text())["primary_sample"]
    assert saved["bootstrap"]["unit"] == "station-direction"
    assert [b["interval_95_points"] for b in saved["road_bootstrap"]] == [[-1.27, -0.99], [-1.7, -1.35], [-0.54, -0.23]]


def test_reanalysis_quotes_the_frozen_intervals_and_gaps(reanalysis):
    saved = json.loads(TEST_2025_JSON.read_text())["primary_sample"]
    assert reanalysis["bootstrap"]["unit"] == "station" and reanalysis["stations"] == saved["stations"]
    for row, old in zip(reanalysis["comparisons"], saved["road_bootstrap"]):
        assert (row["method"], row["compared_with"]) == (old["method"], old["compared_with"])
        assert row["wape_gap_points"] == old["wape_gap_points"]
        assert row["station_direction_interval_95_points"] == old["interval_95_points"]
        assert row["verdict_changed"] == (row["station_verdict"] != old["verdict"])


def test_reanalysis_markdown_matches_its_json(reanalysis):
    from pipeline.reanalysis_2025 import OUTPUT_MD, to_markdown
    assert OUTPUT_MD.read_text() == to_markdown(reanalysis)
    assert "post hoc" in OUTPUT_MD.read_text()


@requires_tmas
def test_a_fresh_reanalysis_reproduces_the_saved_file(reanalysis):
    from pipeline.reanalysis_2025 import build
    assert json.loads(json.dumps(build())) == reanalysis
