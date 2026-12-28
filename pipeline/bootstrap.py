"""95% intervals for the WAPE gap between two methods, resampling whole stations.

Why stations and not station-directions: the two directions of one road share the same
weather, closures, holidays, detours and counter outages, so their errors rise and fall
together. Resampling them as if they were two unrelated roads counts that shared evidence
twice, and the interval comes out too narrow. Drawing a station brings both of its
directions with it (a cluster bootstrap), so each resample is "a different set of
stations like these".

pipeline.test_evaluation.road_bootstrap (station-directions) stays unchanged: the frozen
2025 protocol names it, and its saved results must keep reproducing. New analyses use
station_bootstrap; resampled_gap(..., by=KEY) reproduces the old intervals for comparison.
"""

import numpy as np
import pandas as pd

from pipeline.forecast import KEY

RESAMPLES = 2000
SEED = 0
UNITS = {("station_id",): "station", tuple(KEY): "station-direction"}


def verdict(low: float, high: float) -> str:
    return ("lower WAPE (interval excludes 0)" if high < 0 else
            "higher WAPE (interval excludes 0)" if low > 0 else "no clear difference (interval includes 0)")


def resampled_gap(scored: pd.DataFrame, a: str, b: str, by: list, resamples: int = RESAMPLES,
                  seed: int = SEED) -> dict:
    """WAPE(a) - WAPE(b) and its 95% interval when the groups in `by` are resampled with replacement.

    Each group's total error and total volume stay together. WAPE is a ratio of sums, so
    summing a station's two directions first and then resampling stations is the same as
    resampling stations and keeping all of their hours.
    """
    units = scored.groupby(by).apply(
        lambda g: pd.Series({"actual": g.actual.sum(), "err_a": (g.actual - g[a]).abs().sum(),
                             "err_b": (g.actual - g[b]).abs().sum()}), include_groups=False)
    actual, err_a, err_b = (units[c].to_numpy() for c in ("actual", "err_a", "err_b"))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(units), size=(resamples, len(units)))
    gaps = (err_a[picks].sum(axis=1) - err_b[picks].sum(axis=1)) / actual[picks].sum(axis=1)
    low, high = np.percentile(gaps, [2.5, 97.5])
    observed = (err_a.sum() - err_b.sum()) / actual.sum()
    return {"method": a, "compared_with": b, "wape_gap_points": round(100 * observed, 2),
            "interval_95_points": [round(100 * low, 2), round(100 * high, 2)],
            "verdict": verdict(low, high), "unit": UNITS.get(tuple(by), "+".join(by)), "units": len(units)}


def station_bootstrap(scored: pd.DataFrame, a: str, b: str, resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    """The interval used for decisions from 2026-10-25 on: whole stations, both directions together."""
    return resampled_gap(scored, a, b, ["station_id"], resamples, seed)
