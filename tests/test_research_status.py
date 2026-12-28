"""Checks for the research bundle (datasets/app/research.json).

While the experiment has not been run, the bundle must say so and contain no
results. The coverage facts must match a fresh count of the downloaded files.
"""

import json

import jsonschema
import pytest

from pipeline.build_research_status import RESEARCH_JSON, build
from pipeline.paths import PROJECT_ROOT
from tests.conftest import requires_tmas

SCHEMA = PROJECT_ROOT / "docs" / "research.schema.json"


@pytest.fixture(scope="module")
def research():
    return json.loads(RESEARCH_JSON.read_text())


def test_matches_schema(research):
    jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text())).validate(research)


def test_no_results_while_in_progress(research):
    if research["status"] == "in_progress":
        assert research["results"] is None
    else:
        assert research["status"] == "complete" and research["results"] is not None


def test_results_are_copied_from_the_verified_files(research):
    results = research["results"]
    if results is None:
        pytest.skip("no results yet")
    datasets = PROJECT_ROOT / "datasets"
    test = json.loads((datasets / "forecast_test_2025.json").read_text())
    validation = json.loads((datasets / "forecast_validation_gbm.json").read_text())
    windows = json.loads((datasets / "forecast_validation_windows.json").read_text())
    primary = test["primary_sample"]
    shown = {m["id"]: m for m in results["test"]["methods"]}
    for file_id, app_id in (("seasonal_naive", "seasonal_naive"), ("historical_average", "historical_average"),
                            ("linear_12", "linear"), ("gbm_12", "gbm")):
        assert shown[app_id]["wape"] == primary["results"][file_id]["wape"]
        assert shown[app_id]["mae"] == primary["results"][file_id]["mae"]
    assert results["test"]["hours"] == primary["hours"]
    assert results["protocol"]["sha256"] == test["protocol_sha256"]
    # Validation: baselines and 12-month models are on the same hours
    assert results["validation"]["hours"] == validation["common_eligible_hours"] == windows["milestone_hours"]
    full = {(r["window_months"], r["model"]): r["wape"] for r in windows["results_on_all_milestone_hours"]}
    shown_val = {m["id"]: m["wape"] for m in results["validation"]["methods"]}
    assert shown_val["gbm"] == full[(12, "gbm")] and shown_val["linear"] == full[(12, "linear")]
    assert shown_val["seasonal_naive"] == validation["overall"]["seasonal_naive"]["wape"]
    assert len(results["roads"]) == primary["station_directions"]
    assert sum(r["hours"] for r in results["roads"]) == primary["hours"]


def test_splits_are_chronological_and_do_not_overlap(research):
    train, validation, test = research["design"]["splits"]
    assert (train["id"], validation["id"], test["id"]) == ("train", "validation", "test")
    assert train["end"] < validation["start"] <= validation["end"] < test["start"] <= test["end"]


def test_scope_note_separates_tmas_from_hayden_rowe(research):
    assert "not predict" in research["design"]["scope_note"]


def test_candidates_meet_the_stated_rule(research):
    candidates = research["dataset"]["candidates"]
    assert len(candidates) == research["dataset"]["candidate_count"]
    for station in candidates:
        assert station["coverage_percent"] >= 85
        assert station["functional_class"][0] in "34567"
    ids = [s["station_id"] for s in candidates]
    assert ids == sorted(ids)
    assert research["example_station"]["station_id"] == candidates[0]["station_id"]


def test_example_series_has_no_invented_days(research):
    for series in research["example_station"]["series"]:
        dates = [p["date"] for p in series["points"]]
        assert dates == sorted(set(dates))                     # each day at most once, in order
        assert research["dataset"]["period_start"] <= dates[0] and dates[-1] <= research["dataset"]["period_end"]


@requires_tmas
def test_saved_bundle_matches_a_fresh_build(research):
    assert research == json.loads(json.dumps(build()))
