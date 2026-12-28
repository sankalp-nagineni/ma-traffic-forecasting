"""Checks for the exported 2025 predictions (pipeline/export_forecasts.py).

Hand-made data checks the logic (missing hours, status letters, leakage, the
reproduction guard). The saved-file checks recompute the 2025 test results from
what the app actually loads.
"""

import json

import numpy as np
import pandas as pd
import pytest

from pipeline.export_forecasts import (OUT_DIR, check_against_saved, hour_grid, plain_location, predict_2025,
                                       status_grid, suggested_date, year_hours)
from pipeline.forecast import mae, wape
from pipeline.test_evaluation import PROTOCOL_SHA256, RESULTS_CSV as TEST_CSV, RESULTS_JSON as TEST_JSON
from tests.conftest import requires_tmas
from tests.test_forecast import hourly

FORECASTS_PRESENT = (OUT_DIR / "index.json").exists()
requires_export = pytest.mark.skipif(not FORECASTS_PRESENT, reason="run python -m pipeline.export_forecasts first")


# ---- Station names ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw, plain", [
    ("RTE. 12 NORTH OF RTE.I-190", "Route 12 north of Route I-190"),
    ("route 8  S.OF LANESBOROUGH T.L.", "Route 8 south of Lanesborough town line"),
    ("WASHINGTON STREET EAST OF SOUTH ST.", "Washington Street east of South Street"),
    ("WORTHINGTON ROAD 1.5 MI.S.OF JCT.OF RTES.66 & 112", "Worthington Road 1.5 miles south of junction of Routes 66 & 112"),
    ("ROUTE 49 SOUTH OF E.BROOKFIELD", "Route 49 south of East Brookfield"),
    ("Edgartown West Tisbury Roadï¿½", "Edgartown West Tisbury Road"),
    ("SOUTH MAIN STREET AT CONNECTICUT STATE LINE", "South Main Street at Connecticut state line"),
    ("Rtes. 7 & 20 NORTH OF RTE.7A JUNCTION", "Routes 7 & 20 north of Route 7A junction"),
])
def test_plain_location(raw, plain):
    assert plain_location(raw) == plain


# ---- Grids keep missing hours missing ----------------------------------------------------------

def test_hour_grid_leaves_missing_hours_empty():
    hours = year_hours()
    values = pd.Series([10.04, 20.0], index=[hours[0], hours[2]])
    grid = hour_grid(values, 1)
    assert len(grid) == 365 and all(len(day) == 24 for day in grid)
    assert grid[0][:4] == [10.0, None, 20.0, None]                  # nothing is filled in
    assert all(v is None for day in grid[1:] for v in day)


def test_status_letters():
    hours = year_hours()
    raw = pd.DataFrame({"station_id": "A", "direction": "1", "timestamp": hours[:72], "volume": 5})
    raw.loc[raw.timestamp.dt.day == 2, "volume"] = 0                  # 2 Jan: zero all day (out of service)
    raw = raw[raw.timestamp != hours[5]]                              # 1 Jan 05:00: no record
    evaluated = pd.DataFrame({"timestamp": hours[:72], "scored": [h.day == 3 for h in hours[:72]]})
    status = status_grid(raw, evaluated)
    assert status[0] == "lllll" + "n" + "l" * 18                      # recorded, not scored; one missing hour
    assert status[1] == "o" * 24
    assert status[2] == "s" * 24
    assert status[3] == "n" * 24                                      # no data after 3 Jan


def test_suggested_date_prefers_a_full_midweek_autumn_day():
    payload = {"dates": ["2025-10-14", "2025-10-15", "2025-10-18", "2025-11-04"],
               "status": ["s" * 24, "s" * 23 + "l", "s" * 24, "s" * 24]}
    assert suggested_date(payload) == "2025-10-14"                    # Tuesday; 15th is incomplete, 18th a Saturday
    assert suggested_date({"dates": ["2025-01-01"], "status": ["n" * 24]}) is None


# ---- No leakage, and the reproduction guard --------------------------------------------------------

@pytest.fixture(scope="module")
def toy_2025():
    """Two roads, Dec 2023 - Feb 2025, enough for the 12-month window."""
    a = hourly("2023-12-01", "2025-02-28", volume=lambda ts: ts.hour + 1 + (ts.dayofweek == 6), station="A")
    b = hourly("2023-12-01", "2025-02-28", volume=lambda ts: 10 * (ts.hour + 1), station="B")
    return pd.concat([a, b], ignore_index=True)


def test_predictions_are_only_for_2025(toy_2025):
    evaluated = predict_2025(toy_2025)
    assert evaluated.timestamp.min() >= pd.Timestamp("2025-01-01")
    assert evaluated[evaluated.scored].prediction.notna().all()


def test_a_days_own_counts_never_change_its_predictions(toy_2025):
    # Predictions for 28 Feb use counts from at least 24 hours earlier and a model trained on 2024 only.
    busier = toy_2025.copy()
    busier.loc[busier.timestamp.dt.floor("D") == pd.Timestamp("2025-02-28"), "volume"] *= 100
    day = lambda t: t[t.timestamp.dt.floor("D") == pd.Timestamp("2025-02-28")].prediction.to_numpy()
    assert np.allclose(day(predict_2025(toy_2025)), day(predict_2025(busier)))


def test_guard_refuses_results_that_do_not_match(toy_2025):
    evaluated = predict_2025(toy_2025)
    scored = evaluated[evaluated.scored]
    saved = {"primary_sample": {"hours": len(scored), "results": {"gbm_12": {
        "wape": round(wape(scored.actual, scored.prediction), 4), "mae": round(mae(scored.actual, scored.prediction), 2)}}}}
    roads = pd.DataFrame([{"station_id": s, "direction": d, "hours": len(g),
                           "wape_gbm_12": round(wape(g.actual, g.prediction), 4), "mae_gbm_12": round(mae(g.actual, g.prediction), 2),
                           "wape_seasonal_naive": round(wape(g.actual, g.seasonal_naive), 4)}
                          for (s, d), g in scored.groupby(["station_id", "direction"])])
    check_against_saved(evaluated, saved, roads)                      # matches: no error
    wrong = evaluated.copy()
    wrong.loc[wrong.scored.idxmax(), "prediction"] += 500             # one prediction changed
    with pytest.raises(RuntimeError, match="do not reproduce"):
        check_against_saved(wrong, saved, roads)


# ---- The files the app loads ------------------------------------------------------------------------

@pytest.fixture(scope="module")
def exported():
    index = json.loads((OUT_DIR / "index.json").read_text())
    return index, {r["file"]: json.loads((OUT_DIR / r["file"]).read_text()) for r in index["roads"]}


@requires_export
def test_every_station_direction_is_exported(exported):
    index, files = exported
    saved = pd.read_csv(TEST_CSV, dtype={"station_id": str, "direction": str})
    assert len(index["roads"]) == len(saved) == len(files) == 78
    assert {r["file"] for r in index["roads"]} == {f"{s}_{d}.json" for s, d in zip(saved.station_id, saved.direction)}
    assert sorted(p.name for p in OUT_DIR.glob("*.json")) == sorted([*files, "index.json"])   # no stray files
    assert index["protocol_sha256"] == PROTOCOL_SHA256
    assert index["period"] == ["2025-01-01", "2025-12-31"] and index["training_period"] == ["2024-01-01", "2024-12-31"]


@requires_export
def test_files_hold_2025_only_and_predictions_only_where_scored(exported):
    _, files = exported
    for road in files.values():
        assert len(road["dates"]) == 365 and road["dates"][0] == "2025-01-01" and road["dates"][-1] == "2025-12-31"
        for status, predicted, actual, last_week in zip(road["status"], road["predicted"], road["actual"], road["last_week"]):
            for s, p, a, w in zip(status, predicted, actual, last_week):
                assert (p is not None) == (s == "s") and (w is not None) == (s == "s")
                assert (a is None) == (s == "n")                      # no recorded data means no actual value


@requires_export
def test_exported_predictions_reproduce_the_saved_test_results(exported):
    index, files = exported
    saved = json.loads(TEST_JSON.read_text())["primary_sample"]
    saved_roads = pd.read_csv(TEST_CSV, dtype={"station_id": str, "direction": str}).set_index(["station_id", "direction"])
    all_actual, all_pred = [], []
    for road in index["roads"]:
        data = files[road["file"]]
        pairs = [(a, p) for st, ps, acts in zip(data["status"], data["predicted"], data["actual"])
                 for s, p, a in zip(st, ps, acts) if s == "s"]
        actual, pred = np.array([a for a, _ in pairs], float), np.array([p for _, p in pairs], float)
        row = saved_roads.loc[(road["station_id"], road["file"].split("_")[1].removesuffix(".json"))]
        assert len(pairs) == row.hours == road["hours_scored"]
        # Predictions are stored to 0.1 vehicle, so the recomputed metrics may differ only by that rounding
        assert wape(actual, pred) == pytest.approx(row.wape_gbm_12, abs=6e-5)
        assert mae(actual, pred) == pytest.approx(row.mae_gbm_12, abs=0.006)
        assert road["test_wape"] == row.wape_gbm_12 and road["test_mae"] == row.mae_gbm_12
        all_actual.append(actual)
        all_pred.append(pred)
    actual, pred = np.concatenate(all_actual), np.concatenate(all_pred)
    assert len(actual) == saved["hours"] == index["reproduced"]["hours"]
    assert round(wape(actual, pred), 4) == saved["results"]["gbm_12"]["wape"] == index["reproduced"]["wape"]
    assert mae(actual, pred) == pytest.approx(saved["results"]["gbm_12"]["mae"], abs=0.006)


@requires_export
def test_same_hour_last_week_is_the_recorded_count_168_hours_earlier(exported):
    # Checks the alignment of the comparison values inside the export: no shifted or future values.
    _, files = exported
    for road in list(files.values())[:10]:
        flat = lambda key: [v for day in road[key] for v in day]
        actual, last_week, status = flat("actual"), flat("last_week"), "".join(road["status"])
        for i in range(168, len(actual)):
            if status[i] == "s" and actual[i - 168] is not None:
                assert last_week[i] == actual[i - 168]


@requires_tmas
@requires_export
def test_recorded_counts_match_the_source_files(exported):
    from pipeline.tmas import load_all
    index, files = exported
    road = files[index["roads"][0]["file"]]
    station, direction = road["station_id"], index["roads"][0]["file"].split("_")[1].removesuffix(".json")
    raw = load_all([station])
    raw = raw[(raw.direction == direction) & (raw.timestamp >= "2025-01-01")].set_index("timestamp").volume
    for day_index in (0, 100, 200, 300):
        day = pd.Timestamp(road["dates"][day_index])
        for hour in (0, 8, 17):
            ts = day + pd.Timedelta(hours=hour)
            expected = int(raw[ts]) if ts in raw.index else None
            assert road["actual"][day_index][hour] == expected
