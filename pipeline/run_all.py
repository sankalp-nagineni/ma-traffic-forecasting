"""Rebuild every result and the app bundles from the public TMAS files, in order.

    python -m pipeline.download_tmas    # once, about 1.2 GB of downloads
    python -m pipeline.run_all
"""

from pipeline import (build_research_status, export_forecasts, forecast, gbm_model, linear_model, reanalysis_2025,
                      short_count, test_evaluation, window_experiment)


def main() -> None:
    # 1. Station list and coverage facts (counted before the test year only)
    build_research_status.main()
    # 2. Baselines and models on the validation period (reads the station list written above)
    forecast.main()
    linear_model.main()
    gbm_model.main()
    window_experiment.main()
    # 3. Final 2025 test (frozen protocol; never overwrites, a rerun only checks reproduction)
    test_evaluation.main()
    # 3a. The same test's intervals with whole stations resampled (post hoc; the frozen record is untouched)
    reanalysis_2025.main()
    # 3b. The 2025 predictions, hour by hour, for the app (refuses to write unless they reproduce step 3)
    export_forecasts.main()
    # 4. Copy the verified results into the app's research bundle (station selection above is unchanged)
    build_research_status.main()
    # 5. Short-count experiment on the same stations (docs/short_count_rules.md; reads 2022-2024 only)
    short_count.main()


if __name__ == "__main__":
    main()
