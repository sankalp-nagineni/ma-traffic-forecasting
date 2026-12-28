# Forecasting experiment: data rules

These rules were fixed **before** any model was scored (17-18 Oct 2026), so they could not be tuned to make a model look better. Code: `pipeline/forecast.py`. Tests: `tests/test_forecast.py`.

## 1. Time periods

| Period | Dates (whole days, inclusive) | Used for |
|---|---|---|
| Training | 2022-01-01 to 2024-06-30 | Hour-of-week averages (and, later, model fitting) |
| Validation | 2024-07-01 to 2024-12-31 | Scoring while choosing settings |
| Test | 2025-01-01 to 2025-12-31 | Scored **once**, at the very end |

During validation, `load_all(..., before=2025-01-01)` does not read the 2025 files at all, and `validation_table` refuses any row on or after 2025-01-01.

## 2. Station selection (no test-year information)

A station is a candidate if:
- it is not a freeway (FHWA functional class 3-7);
- it has counts in both directions;
- each direction has at least 85% usable days (more than zero vehicles that day) between **2022-01-01 and 2024-12-31**.

Coverage was first counted over 2022-2025, which let the test year influence which stations were chosen. With the corrected rule:
- **Removed:** 001179, 001950 and MVC405. Each was below 85% before 2025 and qualified only because 2025 had good coverage.
- **Added:** 008087, with 96% before 2025. It had been dropped only because of poor coverage in 2025.

Result: 39 candidates (previously 41).

## 3. Zero-count hours

- **A whole day of zeros in one direction is a counter outage.** All 24 hours of that day are removed. They are not predicted and are not used as past values. A road carrying thousands of vehicles a day does not really carry none.
- **A single zero hour on a normal day is kept.** On quiet roads at night, zero vehicles is plausible, and one hour cannot be told apart from a fault.
- The rule looks only at that day's own counts, so it needs no future information.
- In the 39 stations, no direction has a whole day of zeros. The rule is kept and tested so it applies if such days appear.

## 4. Missing values

- **Nothing is filled in.** In TMAS, missing data means whole days that have no record.
- An hour is **eligible** only if all three exist:
  - its actual count (not on an outage day);
  - the count exactly 168 hours earlier (not missing, not on an outage day);
  - a training-period average for the same station, direction and hour of the week.
- Every method is scored on **the same eligible hours**, so no method can skip hours that are hard for it.
- Each exclusion is counted and saved with its reason in `datasets/forecast_validation.json`.

## 5. Rules added for the linear model (milestone 2, 18 Oct 2026)

**Information rule.**
- A feature may use only counts recorded at least 24 hours before the target hour: here, the counts exactly 24 and 168 hours earlier, plus the target's hour and weekday, which are known in advance.
- A stricter setup, for example a forecast issued at noon the day before, would rule out lag 24 for some hours. The project follows the written 24-hour rule.

**Fitting.**
- One `LinearRegression` per station-direction, fitted only on training hours (2022-01-01 to 2024-06-30) with lags taken from training hours.
- **No settings were tuned.** There was a single validation run.

**Encoding.**
- Hour and weekday are one-hot encoded, with the first category dropped: 23 + 6 columns.
- A sin/cos encoding would force one smooth wave per day and could not show separate morning and evening peaks.

**Negative predictions** are set to 0. This was decided before scoring, and the number clipped is reported.

**Common hours.**
- All methods are scored on the milestone-1 eligible hours that also have a count 24 hours earlier.
- Because this set is slightly smaller, the baselines are re-scored on it. The milestone-1 file (`datasets/forecast_validation.json`) is left unchanged.

## 5b. Rules added for gradient boosting (milestone 3, 18 Oct 2026)

**Same inputs.** The same training rows (1,546,056 complete-lag training hours), the same four features and the same 319,248 validation hours as the linear model. Hour and weekday are plain numbers, because trees can split them at any value.

**Model.**
- **One** `HistGradientBoostingRegressor` for all station-directions, as fixed in the design before any scores.
- It is not told which station a row is from, whereas each linear model is fitted to one road.

**Settings.**
- scikit-learn defaults with `random_state=0`, fitted once, with no tuning.
- **Default early stopping** (on automatically above 10,000 rows):
  - A **shuffled** 10% of the training hours (154,606) is set aside and not used to grow trees, which are grown on the other 1,391,450.
  - Training stops if the loss on the 10% does not improve by more than 1e-7 for 10 rounds in a row, with at most 100 rounds.
  - The 10% is chosen at random rather than by time, so its hours are mixed in with the fitting hours. That affects only when training stops; validation and 2025 hours are never involved.
  - In this run all **100 of 100** rounds were used, so it never stopped early.

**Missing values.** The model can handle missing values on its own, but this is not used: rows with missing lags are excluded exactly as for the linear model.

**Negative predictions** are set to 0, as for the linear model. None occurred.

## 6. Metrics

- **WAPE** = sum of |actual − predicted| ÷ sum of actual, over the eligible hours. A miss in a busy hour counts more than the same miss in a quiet hour.
- **MAE** = the average of |actual − predicted|, in vehicles per hour.
- Both are reported overall and for each station-direction, so busy roads cannot hide poor results on quiet ones.
- Both refuse empty input and missing values; WAPE also refuses a total actual volume of zero.

## 7. Rules for the training-window experiment (milestone 4, 18 Oct 2026)

Fixed before any window was scored.

**Windows.** 1, 3, 6, 12, 24 and 30 months, all ending 2024-06-30. They start on 2024-06-01, 2024-04-01, 2024-01-01, 2023-07-01, 2022-07-01 and 2022-01-01.

**Lags outside the window (strict rule).**
- A training row is used only if its target hour **and** both lag hours are inside the window. So the first 7 days of each window give no training rows.
- A window stands for "all the counts you have".
- The 30-month window is therefore the same as the earlier runs.
- A test checks that filtering the shared rows gives exactly the rows you get by rebuilding features from the window's counts alone.

**Validation features are the same for every window.** A validation hour's lags come from the hours just before it (late June 2024 or earlier validation days), as if the counter kept running after training.

**Minimum data for a per-road linear model:** at least 168 complete-lag training hours in the window. Otherwise that road gets no linear model for that window, and this is counted. Gradient boosting is one shared model, so it always fits.

**Fixed settings.** Features, model settings, the clipping rule and `random_state=0` are unchanged. Nothing is tuned.

**Samples.**
- The main table uses only hours that **every** window and **both** models predict.
- A second table scores each window and model that covers all of the earlier milestones' hours on all of them.
- Every window's own eligible count is reported.

## Known limitations of these rules

- The 168-hour lag is unavailable for a week after any missing day, so the hours right after a gap are not scored.
- The validation half-year includes holidays (4 July, Thanksgiving, Christmas). Neither baseline knows about holidays, and "same hour last week" is hurt in the week after one.
- The 24-hour lag is likewise unavailable on the day after a missing day, so the linear comparison scores slightly fewer hours than milestone 1.
- The linear model's hour pattern is the same on every weekday (no hour × weekday interaction). It has no month, holiday or trend terms, and its coefficients are fixed after June 2024.
- **Window length is confounded with season and age.** Longer windows also contain more seasons and older (2022) data. Only windows of 12 months or more include a July-December period like the validation period.
- **The 168-hour minimum turned out to be low** for a 31-coefficient linear model. One road (000189 northbound, 16 June days) passed it with 192 hours and produced a 167% WAPE in the 1-month window. The threshold was not changed after seeing this.
- Results describe these 39 Massachusetts stations, not Hayden Rowe Street.
