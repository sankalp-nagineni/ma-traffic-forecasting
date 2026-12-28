# Short-count experiment: rules (written before any score)

*Written 2026-10-24, before the experiment was run. Code: `pipeline/short_count.py`. Tests: `tests/test_short_count.py`.*

## Why

Many local traffic studies count a road for only a day or two. This question came from Hayden Rowe Street in Hopkinton, where this project has no long-running count. A single road's short count cannot show how well it describes other days, but the 39 FHWA roads can, because they were counted all year. So we pretend each of those roads was counted only on the **same two days** and ask how well that predicts its later weekdays.

The results describe those 39 roads. Applying them to any other road assumes it behaves like them, which this experiment cannot test.

*Public-version note (2026-12-28): the reason given above was reworded to remove details of a local traffic study. The data, periods, methods and decision rules below are unchanged.*

## Question

For a road counted only on 2022-09-20 and 2022-09-21, how large is the error when its hourly volumes on weekdays in 2023 and 2024 are predicted from that count? Does adjusting the count with month and weekday factors from other roads help? How much worse is a two-day count than a full year of the road's own history?

## Data

- **Stations:** the 39 candidate stations of the regional experiment (`docs/forecasting_rules.md`, section 2), both directions.
- **A station-direction is used** only if both count days are complete (24 hours each) and not outage days.
- **Outage days** (24 zero hours in one direction) are removed everywhere, as in the regional rules. Nothing is filled in.
- **2025 is not read.** The loader stops at 2024-12-31.

## Periods

| Use | Dates |
|---|---|
| The "short count" | 2022-09-20 and 2022-09-21 |
| Factors and the full-history reference | 2022-01-01 to 2022-12-31 |
| Scored days | Monday-Friday, 2023-01-01 to 2024-12-31 |

## Methods (fixed; nothing is tuned)

1. **Repeat the count (`short_count_profile`).** Predict hour *h* of any scored day as the mean of the two count days at hour *h*.
2. **Count × regional factor (`short_count_factored`).** Method 1 multiplied by a factor for the scored day's month and weekday:
   factor(month, weekday) = (sum over *other* station-directions of their mean daily volume on that weekday in that month of 2022) ÷ (sum over the same station-directions of their mean daily volume on the two count days).
   "Other" excludes **both** directions of the road being predicted (leave one station out). Only station-directions with both count days and at least one day of that month-weekday in 2022 contribute. The factor scales the whole day; the hour shape still comes from the count.
3. **Reference: a full year of the road's own history (`own_history`).** The road's own 2022 mean for the same weekday and hour. Hayden Rowe has nothing like this; it shows what a short count costs.

## Scored hours

Every hour of every scored day that has a recorded count and a prediction from all three methods. Every method is scored on the same hours. Exclusions are counted.

## Metrics

- **Hourly WAPE** (sum of |error| ÷ sum of actual), pooled and per station-direction (median and worst).
- **Daily-total WAPE**, the same on daily sums, because short counts are often used to estimate daily volume.
- By year (2023 vs 2024: one and two years after the count) and by month.
- A second table without US federal holidays.
- **Road bootstrap:** station-directions resampled 2,000 times (seed 0) for the gaps factored − profile, profile − own history and factored − own history.

## Decision rules (before seeing results)

- "Better" means lower pooled hourly WAPE **and** a 95% road-bootstrap interval that excludes 0. Otherwise: "no clear difference".
- Expected directions, stated in advance: (H1) factors help, factored < profile; (H2) a full year beats two days, own history < profile; (H3) errors are larger in 2024 than in 2023 for the count-based methods.
- Results are reported as measured, including if a hypothesis fails.

## Known limitations

- The FHWA stations are mostly larger state roads; Hayden Rowe is a school-dominated collector.
- Mid-September may not represent the school year; that is part of what is being measured.
- Factors are pooled across Massachusetts, not local to Hopkinton.
- Weekends are not scored: a weekday count says little about weekends, and Hayden Rowe questions concern school days.

## Amendment, 2026-10-25 (after the first run): bootstrap unit

Apart from the public-version note, the text above is unchanged from before the run. One rule was changed afterwards:

- **Change:** the road bootstrap now resamples the **37 stations**, each with both of its directions, instead of the 74 station-directions. The decision rule ("better" = lower pooled hourly WAPE and a 95% interval that excludes 0) now uses this station interval.
- **Why:** the two directions of a road share weather, closures, holidays and counter outages, so their errors move together. Resampling them as independent roads counts that shared evidence twice and makes the intervals too narrow. The problem was found in a review of the method, not from the results.
- **What changed:** all three verdicts are the same. The intervals are 10-40% wider. The original station-direction intervals are recomputed in every run (`station_direction_bootstrap_superseded` in `datasets/short_count_results.json`), and the original output files are kept unchanged in `datasets/superseded/2026-10-24_station_direction_bootstrap/`.
- Code: `pipeline/bootstrap.py`. Tests: `tests/test_bootstrap.py`.
