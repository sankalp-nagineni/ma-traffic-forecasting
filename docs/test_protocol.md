# Final held-out test (2025): frozen protocol

Written on 20 Oct 2026, **before any model was scored on 2025 data**. Every choice below was made from the validation results (Jul-Dec 2024) only. The evaluation code (`pipeline/test_evaluation.py`) stores this file's SHA-256 fingerprint and refuses to run if the file has been changed. It never overwrites saved results; a rerun only checks that they are reproduced.

## 1. Question

On unseen data (all of 2025), how do the two forecasting models compare with the two simple baselines? Does the training-window pattern seen in validation still hold?

## 2. Data

- **Stations:** the same 39 FHWA TMAS non-freeway stations (78 station-directions), chosen using only data before 2025 (`docs/forecasting_rules.md`, section 2).
- **Test period:** 2025-01-01 00:00 to 2025-12-31 23:00. This is the first time the 2025 files are read for modelling.
- **Training data:** up to 2024-12-31 23:00 only. The design always said models are "retrained up to 2024-12-31" after validation.

## 3. Methods (no new features, no tuning)

| Method | Training data | Settings |
|---|---|---|
| Same hour last week | none (count 168 hours earlier) | as in validation |
| Hour-of-week average | all history before 2025 (2022-01-01 to 2024-12-31) | the validation rule: "all available history before the evaluated period" |
| Linear regression | **12 months**, 2024-01-01 to 2024-12-31 | one model per station-direction, unchanged |
| Gradient boosting | **12 months**, 2024-01-01 to 2024-12-31 | one shared model, scikit-learn defaults, `random_state=0`, unchanged |

**Why 12 months:**
- 12 months had the lowest validation WAPE for both models (gradient boosting 9.48%, linear 10.63%), and gradient boosting with 12 months was the best of all 12 model/window combinations.
- This was decided before seeing 2025.

**Primary model:** gradient boosting, 12-month window.

**Replication of the window experiment.** Both models are also trained on windows of 1, 3, 6, 12, 24 and 30 months ending 2024-12-31, which start on 2024-12-01, 2024-10-01, 2024-07-01, 2024-01-01, 2023-01-01 and 2022-07-01. The rules are the same as validation (`docs/forecasting_rules.md`, section 7): the strict window rule, and a 168-hour minimum for a per-road linear model.

## 4. Eligibility (identical to validation)

- **Outage days** (a direction with zero vehicles for a whole day) are removed. Nothing is filled in.
- **A test hour is eligible** if its actual count, its count 24 hours earlier, its count 168 hours earlier, and its hour-of-week average all exist.
- **Lags** come from the hours before the target: late December 2024 or earlier 2025 hours. This assumes the counter keeps running, as in validation.
- **Negative predictions** are set to 0.

## 5. Shared samples

- **Primary sample:** the eligible hours that all four primary methods predict (the two baselines, 12-month linear, and 12-month gradient boosting).
- **Window sample:** the eligible hours that all 12 window/model combinations predict.
- Hours excluded from either sample are counted and reported, with reasons.

## 6. Metrics and uncertainty

- **WAPE** (sum of |error| ÷ sum of actual) and **MAE** (vehicles per hour), overall and for each station-direction.
- **Skill vs same hour last week** = 1 − WAPE ÷ (same-hour-last-week WAPE).
- **Road bootstrap:**
  - Resample the station-directions with replacement 2,000 times (seed 0) and recompute the WAPE gap, giving a 95% interval for: gradient boosting − linear, gradient boosting − same hour last week, and linear − same hour last week.
  - This shows how much the gap depends on which roads happen to be included.
- **Monthly consistency:** WAPE for each of the 12 months of 2025, and in how many months each model beats the others.

## 7. Decision rules (written before seeing results)

- **"Better"** means a lower test WAPE on the primary sample, **and** a 95% road-bootstrap interval for the gap that does not include 0. Otherwise the result is reported as "no clear difference".
- **Reported as measured.** If gradient boosting does worse than linear or a baseline on 2025, that is the result. No rerun with other settings.
- **Window pattern:** described from the window sample. The test is not used to choose a window.

## 8. Scope

These results describe 39 other Massachusetts roads. They are **not** predictions or validated forecasts for Hayden Rowe Street, and they say nothing directly about congestion, which these counts do not measure.
