"""Export the 2025 test predictions so the app can show them hour by hour.

The final test (pipeline/test_evaluation.py) scores the model and keeps only the
summary numbers. This script re-fits the SAME model with the SAME unchanged code
(prepare, window_rows, fit_gbm; 12 months of 2024 history, default settings,
random_state=0) and saves each 2025 prediction next to the recorded count and the
"same hour last week" comparison.

It refuses to write anything unless its predictions reproduce the saved 2025
results exactly: the number of scored hours, the overall WAPE and MAE, and the
WAPE, MAE and hour count of every station-direction. The frozen protocol and the
saved result files are only read, never changed.

Output (served by the app from datasets/app/forecasts/):
    index.json                    roads, their 2025 test metrics, a suggested date
    <station>_<direction>.json    one file per road: 24 values per day for 2025

Each hour has a status letter:
    s  scored: a prediction was made and compared with the recorded count
    n  no recorded data for this hour
    o  the counter reported zero vehicles for the whole day (treated as not working)
    l  no prediction: the count from 24 or 168 hours earlier is missing

    python -m pipeline.export_forecasts
"""

import json
import re

import numpy as np
import pandas as pd

from pipeline.build_research_status import DIRECTION_NAMES, RESEARCH_JSON
from pipeline.forecast import KEY, drop_outage_days, mae, wape
from pipeline.gbm_model import fit_gbm
from pipeline.linear_model import has_lags, prepare
from pipeline.paths import PROJECT_ROOT
from pipeline.test_evaluation import (PRIMARY_WINDOW, RESULTS_CSV as TEST_CSV, RESULTS_JSON as TEST_JSON, TEST_PERIODS,
                                      check_protocol, protocol_fingerprint)
from pipeline.tmas import load_all, vol_files
from pipeline.window_experiment import window_rows

OUT_DIR = PROJECT_ROOT / "datasets" / "app" / "forecasts"
EVAL_START, EVAL_END = TEST_PERIODS["eval_start"], TEST_PERIODS["eval_end"]
GBM = f"gbm_{PRIMARY_WINDOW}"


# ---- Plain-English station names -------------------------------------------------------
# FHWA's location text is upper case with abbreviations ("RTE.12 NORTH OF RTE.I-190").
# The app shows a readable version; the original is kept as location_as_recorded.

EXPANSIONS = [  # applied in order, ignoring case
    (r"\bRTES\.?\s*", "Routes "), (r"\bRTE\.?\s*", "Route "), (r"\bROUTE\.\s*", "Route "),
    (r"\bMI\.\s*", "miles "), (r"\bJCT\.\s*", "junction "),
    (r"\bN\.\s*OF\b", "north of"), (r"\bS\.\s*OF\b", "south of"), (r"\bE\.\s*OF\b", "east of"), (r"\bW\.\s*OF\b", "west of"),
    (r"\bT\.L\.?", "town line"), (r"\bE\.(?=[A-Z])", "East "), (r"\bST\b\.?", "Street"),
]
CONNECTORS = {"of", "at", "and", "between", "to", "the", "miles", "junction"}
DIRECTIONS = {"north", "south", "east", "west"}


def plain_location(raw: str) -> str:
    """'RTE. 12 NORTH OF RTE.I-190' -> 'Route 12 north of Route I-190'."""
    text = re.sub(r"[^\x20-\x7E]", "", raw)                  # drop garbled bytes in the source file
    for pattern, replacement in EXPANSIONS:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    words = text.split()
    out = []
    for i, word in enumerate(words):
        lower, after, before = word.lower(), (words[i + 1].lower() if i + 1 < len(words) else ""), (words[i - 1].lower() if i else "")
        if not word.isalpha():
            out.append(word.upper() if re.fullmatch(r"[a-z]+-\d+|\d+[a-z]", lower) else word)   # I-90, 7A
        elif i > 0 and (lower in CONNECTORS or (lower in DIRECTIONS and after == "of")
                        or (lower == "line" and before in ("town", "state")) or (lower in ("town", "state") and after == "line")):
            out.append(lower)
        else:
            out.append(lower.capitalize())
    return " ".join(out).rstrip(".")


# ---- Predictions -------------------------------------------------------------------------

def predict_2025(hourly: pd.DataFrame) -> pd.DataFrame:
    """The 2025 rows with the frozen model's prediction, exactly as the final test computed them."""
    train_rows, evaluated = prepare(hourly, TEST_PERIODS)
    rows = window_rows(train_rows, PRIMARY_WINDOW, EVAL_START)
    evaluated["prediction"], _ = fit_gbm(rows, evaluated)
    evaluated["scored"] = (evaluated.seasonal_naive.notna() & evaluated.historical_average.notna()
                           & has_lags(evaluated) & evaluated.prediction.notna())
    return evaluated.rename(columns={"volume": "actual"})


def check_against_saved(evaluated: pd.DataFrame, saved: dict, saved_roads: pd.DataFrame) -> dict:
    """Fail loudly unless the predictions reproduce the saved 2025 test results."""
    scored = evaluated[evaluated.scored]
    primary = saved["primary_sample"]
    problems = []
    if len(scored) != primary["hours"]:
        problems.append(f"scored hours {len(scored)} != saved {primary['hours']}")
    overall = {"wape": round(wape(scored.actual, scored.prediction), 4), "mae": round(mae(scored.actual, scored.prediction), 2)}
    expected = {k: primary["results"][GBM][k] for k in ("wape", "mae")}
    if overall != expected:
        problems.append(f"overall {overall} != saved {expected}")
    saved_roads = saved_roads.set_index(["station_id", "direction"])
    for key, g in scored.groupby(KEY):
        if key not in saved_roads.index:
            problems.append(f"{key}: not in the saved results")
            continue
        row = saved_roads.loc[key]
        mine = (len(g), round(wape(g.actual, g.prediction), 4), round(mae(g.actual, g.prediction), 2),
                round(wape(g.actual, g.seasonal_naive), 4))
        theirs = (int(row.hours), float(row[f"wape_{GBM}"]), float(row[f"mae_{GBM}"]), float(row.wape_seasonal_naive))
        if mine != theirs:
            problems.append(f"{key}: (hours, WAPE, MAE, last-week WAPE) {mine} != saved {theirs}")
    if scored.groupby(KEY).ngroups != len(saved_roads):
        problems.append(f"{scored.groupby(KEY).ngroups} roads scored, {len(saved_roads)} saved")
    if problems:
        raise RuntimeError("exported predictions do not reproduce the saved 2025 test:\n  " + "\n  ".join(problems[:20]))
    return overall


# ---- Files for the app ---------------------------------------------------------------------

def year_hours() -> pd.DatetimeIndex:
    return pd.date_range(EVAL_START, EVAL_END + pd.Timedelta(hours=23), freq="h")


def hour_grid(values: pd.Series, digits: int) -> list:
    """A year of hourly values (indexed by timestamp) as 24 values per day; None where there is no value."""
    grid = values.reindex(year_hours()).to_numpy(dtype=float).reshape(-1, 24)
    return [[None if np.isnan(v) else (round(float(v), digits) if digits else int(v)) for v in day] for day in grid]


def status_grid(raw: pd.DataFrame, evaluated: pd.DataFrame) -> list:
    """One letter per hour (see the module docstring), 24 letters per day."""
    hours = year_hours()
    recorded = hours.isin(raw.timestamp)
    outage = hours.isin(raw.timestamp[~raw.timestamp.isin(drop_outage_days(raw).timestamp)])
    scored = hours.isin(evaluated.timestamp[evaluated.scored])
    letters = np.where(~recorded, "n", np.where(outage, "o", np.where(scored, "s", "l")))
    return ["".join(day) for day in letters.reshape(-1, 24)]


def road_payload(raw: pd.DataFrame, evaluated: pd.DataFrame, info: dict) -> dict:
    """One road's 2025 hours: prediction, recorded count, same hour last week and a status letter."""
    scored = evaluated[evaluated.scored].set_index("timestamp")
    return {
        **info,
        "dates": [d.date().isoformat() for d in pd.date_range(EVAL_START, EVAL_END, freq="D")],
        "predicted": hour_grid(scored.prediction, 1),
        "actual": hour_grid(raw.set_index("timestamp").volume, 0),
        "last_week": hour_grid(scored.seasonal_naive, 0),
        "status": status_grid(raw, evaluated),
    }


def suggested_date(payload: dict) -> str | None:
    """A recent midweek school-season day with all 24 hours scored (Sept-Oct, Tue-Thu), for a sensible default."""
    candidates = [(d, s) for d, s in zip(payload["dates"], payload["status"]) if s == "s" * 24]
    if not candidates:
        return None
    midweek = [d for d, _ in candidates if pd.Timestamp(d).dayofweek in (1, 2, 3) and pd.Timestamp(d).month in (9, 10)]
    return (midweek or [d for d, _ in candidates])[-1]


def build(hourly: pd.DataFrame | None = None) -> tuple[dict, dict]:
    """Returns (index, {file name: road payload}). Raises if the saved results are not reproduced."""
    check_protocol()
    research = json.loads(RESEARCH_JSON.read_text())
    stations = {c["station_id"]: c for c in research["dataset"]["candidates"]}
    if hourly is None:
        hourly = load_all(list(stations), before=EVAL_END + pd.Timedelta(days=1))
    saved = json.loads(TEST_JSON.read_text())
    saved_roads = pd.read_csv(TEST_CSV, dtype={"station_id": str, "direction": str})

    evaluated = predict_2025(hourly)
    overall = check_against_saved(evaluated, saved, saved_roads)
    raw_2025 = hourly[(hourly.timestamp >= EVAL_START) & (hourly.timestamp < EVAL_END + pd.Timedelta(days=1))]

    files, roads = {}, []
    for r in saved_roads.sort_values(["station_id", "direction"]).itertuples():
        station = stations[r.station_id]
        name = f"{r.station_id}_{r.direction}.json"
        info = {
            "station_id": r.station_id,
            "direction": DIRECTION_NAMES.get(r.direction, r.direction),
            "location": plain_location(station["location"]),
            "location_as_recorded": station["location"],
        }
        key = (raw_2025.station_id == r.station_id) & (raw_2025.direction == r.direction)
        ev_key = (evaluated.station_id == r.station_id) & (evaluated.direction == r.direction)
        payload = road_payload(raw_2025[key], evaluated[ev_key], info)
        files[name] = payload
        roads.append({**info, "file": name, "suggested_date": suggested_date(payload),
                      "hours_scored": int(r.hours), "mean_hourly_volume": float(r.mean_hourly_volume),
                      "test_wape": float(getattr(r, f"wape_{GBM}")),
                      "test_mae": float(getattr(r, f"mae_{GBM}")),
                      "last_week_wape": float(r.wape_seasonal_naive)})
    index = {
        "generated_by": "python -m pipeline.export_forecasts",
        "what": ("Predictions from the final 2025 test: the frozen model, trained on 2024, predicting each hour of 2025 "
                 "one day ahead. Historical evaluation predictions, not forecasts of the future."),
        "period": [EVAL_START.date().isoformat(), EVAL_END.date().isoformat()],
        "training_period": ["2024-01-01", "2024-12-31"],
        "protocol_sha256": protocol_fingerprint(),
        "reproduced": {"hours": int(evaluated.scored.sum()), "wape": overall["wape"], "mae": overall["mae"],
                       "matches": "datasets/forecast_test_2025.json and forecast_test_2025_by_station.csv"},
        "status_codes": {"s": "scored", "n": "no recorded data", "o": "counter reported zero all day",
                         "l": "no prediction: an earlier count needed by the model is missing"},
        "roads": sorted(roads, key=lambda x: (x["station_id"], x["direction"])),
    }
    return index, files


def main() -> None:
    if not vol_files():
        print("TMAS files not found in raw_public/tmas/; skipping the forecast export.")
        return
    index, files = build()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.json"):
        old.unlink()                         # generated files only; rebuilt below
    for name, payload in files.items():
        (OUT_DIR / name).write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (OUT_DIR / "index.json").write_text(json.dumps(index, indent=1, allow_nan=False) + "\n")
    print(f"Wrote {len(files)} road files and index.json to {OUT_DIR.relative_to(PROJECT_ROOT)} "
          f"(reproduced WAPE {index['reproduced']['wape']}, MAE {index['reproduced']['mae']})")


if __name__ == "__main__":
    main()
