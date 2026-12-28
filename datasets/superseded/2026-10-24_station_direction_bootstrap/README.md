# Superseded: station-direction intervals (2026-10-24)

The original output of the short-count experiment, kept so the correction can be checked.

Its intervals resampled the two directions of a station as if they were separate roads. They share weather, closures and
outages, so `pipeline/short_count.py` now resamples whole stations. The errors themselves did not change. Use
`datasets/short_count_results.json` for the current results.
