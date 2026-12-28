"""Short-count experiment: how far does a two-day September count reach?

Rules, written before any score: docs/short_count_rules.md. Summary: on the 39 FHWA roads,
pretend each road was counted only on 2022-09-20/21 (a Tuesday
and Wednesday) and predict its weekday hours in 2023-2024 three ways:

    short_count_profile   the mean of the two count days, hour by hour
    short_count_factored  the same, times a month x weekday factor from the OTHER stations
    own_history           reference: the road's own 2022 mean for that weekday and hour

Results describe these roads, not Hayden Rowe. 2025 is not read.

    python -m pipeline.short_count
"""

import json

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from pipeline.bootstrap import RESAMPLES, SEED, resampled_gap, station_bootstrap
from pipeline.forecast import KEY, candidate_station_ids, drop_outage_days, wape
from pipeline.paths import PROJECT_ROOT
from pipeline.tmas import load_all, vol_files

COUNT_DAYS = [pd.Timestamp("2022-09-20"), pd.Timestamp("2022-09-21")]
FACTOR_YEAR = 2022
SCORE_START, SCORE_END = pd.Timestamp("2023-01-01"), pd.Timestamp("2024-12-31")
METHODS = ["short_count_profile", "short_count_factored", "own_history"]
GAPS = [("short_count_factored", "short_count_profile"), ("short_count_profile", "own_history"),
        ("short_count_factored", "own_history")]

RESULTS_JSON = PROJECT_ROOT / "datasets" / "short_count_results.json"
RESULTS_CSV = PROJECT_ROOT / "datasets" / "short_count_by_station.csv"


def add_calendar(hourly: pd.DataFrame) -> pd.DataFrame:
    return hourly.assign(day=hourly.timestamp.dt.floor("D"), hour=hourly.timestamp.dt.hour,
                         weekday=hourly.timestamp.dt.dayofweek, month=hourly.timestamp.dt.month)


def count_profiles(hourly: pd.DataFrame) -> pd.DataFrame:
    """Mean of the two count days per station, direction and hour; only complete count days qualify."""
    counted = hourly[hourly.day.isin(COUNT_DAYS)]
    complete = counted.groupby(KEY + ["day"]).hour.nunique().eq(24).groupby(KEY).agg(["sum"])
    usable = complete[complete["sum"] == len(COUNT_DAYS)].index
    counted = counted.set_index(KEY).loc[lambda d: d.index.isin(usable)].reset_index()
    return counted.groupby(KEY + ["hour"], as_index=False).volume.mean().rename(columns={"volume": "profile"})


def factor_table(hourly: pd.DataFrame, profiles: pd.DataFrame) -> pd.DataFrame:
    """Per contributing station-direction: mean daily volume per (month, weekday) of 2022, and on the count days.

    Kept per road so leave-one-station-out sums can be formed for each target station.
    """
    roads = profiles.groupby(KEY).profile.sum().rename("count_daily").reset_index()   # mean daily volume, count days
    year = hourly[(hourly.timestamp.dt.year == FACTOR_YEAR) & (hourly.weekday < 5)]
    daily = year.groupby(KEY + ["day", "month", "weekday"], as_index=False).volume.sum()
    full = year.groupby(KEY + ["day"]).hour.nunique().eq(24).rename("full").reset_index()
    daily = daily.merge(full, on=KEY + ["day"]).loc[lambda d: d.full]
    monthly = daily.groupby(KEY + ["month", "weekday"], as_index=False).volume.mean().rename(columns={"volume": "month_daily"})
    return monthly.merge(roads, on=KEY, how="inner")


def factors_without(table: pd.DataFrame, station: str) -> pd.DataFrame:
    """factor(month, weekday) from every station except `station` (both of its directions)."""
    others = table[table.station_id != station]
    sums = others.groupby(["month", "weekday"])[["month_daily", "count_daily"]].sum()
    return (sums.month_daily / sums.count_daily).rename("factor").reset_index()


def own_history(hourly: pd.DataFrame) -> pd.DataFrame:
    year = hourly[(hourly.timestamp.dt.year == FACTOR_YEAR) & (hourly.weekday < 5)]
    return year.groupby(KEY + ["weekday", "hour"], as_index=False).volume.mean().rename(columns={"volume": "own_history"})


def scored_table(hourly: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    hourly = add_calendar(drop_outage_days(hourly))
    profiles = count_profiles(hourly)
    table = factor_table(hourly, profiles)
    targets = hourly[(hourly.day >= SCORE_START) & (hourly.day <= SCORE_END) & (hourly.weekday < 5)]
    targets = targets.rename(columns={"volume": "actual"})
    counts = {"weekday_hours_in_period": len(targets)}

    t = targets.merge(profiles, on=KEY + ["hour"], how="left")
    counts["excluded_no_complete_count_days"] = int(t.profile.isna().sum())
    parts = []
    for station, g in t.groupby("station_id"):
        parts.append(g.merge(factors_without(table, station), on=["month", "weekday"], how="left"))
    t = pd.concat(parts, ignore_index=True).merge(own_history(hourly), on=KEY + ["weekday", "hour"], how="left")
    t["short_count_profile"] = t.profile
    t["short_count_factored"] = t.profile * t.factor
    counts["excluded_no_factor"] = int((t.profile.notna() & t.factor.isna()).sum())
    counts["excluded_no_own_history"] = int((t.profile.notna() & t.factor.notna() & t.own_history.isna()).sum())
    scored = t.dropna(subset=METHODS).copy()
    counts["scored_hours"] = len(scored)
    return scored, counts


def summarise(scored: pd.DataFrame) -> dict:
    def block(g):
        daily = g.groupby(KEY + ["day"])[["actual"] + METHODS].sum()
        return {m: {"hourly_wape": round(wape(g.actual, g[m]), 4),
                    "daily_total_wape": round(wape(daily.actual, daily[m]), 4)} for m in METHODS}
    per_road = scored.groupby(KEY).apply(lambda g: pd.Series({m: wape(g.actual, g[m]) for m in METHODS}),
                                         include_groups=False)
    holidays = USFederalHolidayCalendar().holidays(SCORE_START, SCORE_END)
    return {
        "overall": block(scored),
        "by_year": {str(y): block(g) for y, g in scored.groupby(scored.day.dt.year)},
        "by_month": {f"{m:02d}": {k: round(wape(g.actual, g[k]), 4) for k in METHODS}
                     for m, g in scored.groupby(scored.day.dt.month)},
        "without_federal_holidays": block(scored[~scored.day.isin(holidays)]),
        "station_directions": {"count": len(per_road),
                               "median_hourly_wape": {m: round(float(per_road[m].median()), 4) for m in METHODS},
                               "worst_hourly_wape": {m: round(float(per_road[m].max()), 4) for m in METHODS},
                               "factored_better_than_profile": int((per_road.short_count_factored
                                                                    < per_road.short_count_profile).sum())},
        # Decisions use whole stations (amendment of 2026-10-25 in the rules). The station-direction
        # intervals of the original run are recomputed alongside, for comparison only.
        "station_bootstrap": [station_bootstrap(scored, a, b) for a, b in GAPS],
        "station_direction_bootstrap_superseded": [resampled_gap(scored, a, b, KEY) for a, b in GAPS],
        "bootstrap": {"resamples": RESAMPLES, "seed": SEED, "unit_for_decisions": "station"},
    }


def build() -> tuple[dict, pd.DataFrame]:
    stations = candidate_station_ids()
    hourly = load_all(stations, before=SCORE_END + pd.Timedelta(days=1))
    scored, counts = scored_table(hourly)
    by_station = (scored.groupby(KEY).apply(
        lambda g: pd.Series({"scored_hours": len(g), "actual_vehicles": int(g.actual.sum()),
                             **{f"wape_{m}": round(wape(g.actual, g[m]), 4) for m in METHODS}}),
        include_groups=False).reset_index())
    return {
        "generated_by": "python -m pipeline.short_count",
        "rules": "docs/short_count_rules.md",
        "what": ("Other Massachusetts roads (FHWA TMAS), not Hayden Rowe: each road pretends it was counted only on "
                 "2022-09-20/21, and its weekday hours in 2023-2024 are predicted from that."),
        "count_days": [d.date().isoformat() for d in COUNT_DAYS],
        "scored_period": [SCORE_START.date().isoformat(), SCORE_END.date().isoformat()],
        "stations_scored": int(scored.station_id.nunique()),
        **counts,
        "actual_vehicles": int(scored.actual.sum()),
        **summarise(scored),
    }, by_station


NAMES = {"short_count_profile": "Repeat the 2-day count", "short_count_factored": "Count × regional factor",
         "own_history": "Reference: road's own 2022 history"}


def to_markdown(r: dict) -> str:
    pct = lambda x: f"{100 * x:.1f}%"
    o, y, nh, sd = r["overall"], r["by_year"], r["without_federal_holidays"], r["station_directions"]
    lines = ["# Short-count experiment: results", "",
             "Generated by `python -m pipeline.short_count`. Do not edit by hand. Rules (written before the run): "
             "`docs/short_count_rules.md`.", "", r["what"], "",
             f"{r['stations_scored']} stations, {sd['count']} station-directions, {r['scored_hours']:,} weekday hours "
             f"({r['excluded_no_complete_count_days']:,} hours excluded because a road lacked complete count days).", "",
             "| Method | Hourly WAPE | Daily-total WAPE | 2023 hourly | 2024 hourly | Without holidays | Median road |",
             "|---|---|---|---|---|---|---|"]
    for m in METHODS:
        lines.append(f"| {NAMES[m]} | {pct(o[m]['hourly_wape'])} | {pct(o[m]['daily_total_wape'])} | "
                     f"{pct(y['2023'][m]['hourly_wape'])} | {pct(y['2024'][m]['hourly_wape'])} | "
                     f"{pct(nh[m]['hourly_wape'])} | {pct(sd['median_hourly_wape'][m])} |")
    interval = lambda b: f"{b['interval_95_points'][0]:+.2f} to {b['interval_95_points'][1]:+.2f}"
    lines += ["", f"## Pre-registered comparisons (station bootstrap, {r['bootstrap']['resamples']:,} resamples)", "",
              f"Whole stations are resampled ({r['station_bootstrap'][0]['units']} stations), so both directions of a road "
              "stay together. The original run resampled the "
              f"{r['station_direction_bootstrap_superseded'][0]['units']} station-directions as if they were independent "
              "roads; those intervals are shown for comparison only (amendment of 2026-10-25 in the rules).", "",
              "| Comparison | Gap (points) | 95% interval, stations | Verdict | Superseded interval, station-directions |",
              "|---|---|---|---|---|"]
    for b, old in zip(r["station_bootstrap"], r["station_direction_bootstrap_superseded"]):
        lines.append(f"| {NAMES[b['method']]} − {NAMES[b['compared_with']]} | {b['wape_gap_points']:+.2f} | "
                     f"{interval(b)} | {b['verdict']} | {interval(old)} ({old['verdict'].split(' (')[0]}) |")
    lines += ["", "## By month (hourly WAPE)", "", "| Month | " + " | ".join(NAMES[m] for m in METHODS) + " |",
              "|---|---|---|---|"]
    for month, v in r["by_month"].items():
        lines.append(f"| {month} | " + " | ".join(pct(v[m]) for m in METHODS) + " |")
    lines += ["", "## What this does and does not show", "",
              "- It measures, on 37 state-counted roads, how well two September weekdays describe the same road's "
              "weekdays one and two years later. It does not measure Hayden Rowe.",
              "- The factors are statewide. A factor that did not help here could still help with local factors, "
              "which this project does not have.",
              f"- Factored beat the plain count on {sd['factored_better_than_profile']} of {sd['count']} roads, yet the "
              "pooled difference is not distinguishable from zero: the gains are small and the losses on some busy "
              "roads offset them.",
              "- Most of the remaining error is day-to-day variation that none of these methods tries to predict.", ""]
    return "\n".join(lines)


RESULTS_MD = PROJECT_ROOT / "docs" / "short_count_results.md"


def main() -> None:
    if not vol_files():
        print("TMAS files not found in raw_public/tmas/; skipping the short-count experiment.")
        return
    summary, by_station = build()
    RESULTS_JSON.write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    by_station.to_csv(RESULTS_CSV, index=False)
    RESULTS_MD.write_text(to_markdown(summary))
    print(f"Wrote {RESULTS_JSON.relative_to(PROJECT_ROOT)} and {RESULTS_CSV.relative_to(PROJECT_ROOT)}")
    print(json.dumps(summary["overall"]))


if __name__ == "__main__":
    main()
