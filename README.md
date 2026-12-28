# Massachusetts Traffic Forecasting

How well can tomorrow's traffic be predicted on Massachusetts roads, and is a machine learning model worth it over just repeating last week's count?

This is the public forecasting part of my Hayden Rowe Traffic Insights project, which started with a question about traffic near a new school in my town. The local part of that project uses documents I don't have clear permission to share, so it isn't included here. Everything in this repository comes from public federal traffic counts.

## Main result

I trained four methods on past counts and tested them once on all of 2025, a year none of them had seen: 608,928 hourly counts from 39 stations, each counted in two directions.

| Method | Error (WAPE) | Average miss per hour |
|---|---|---|
| **Gradient boosting** | **9.89%** | **29.5 vehicles** |
| Linear regression | 11.03% | 32.9 vehicles |
| Same hour last week | 11.40% | 34.0 vehicles |
| Average for that hour and weekday | 12.51% | 37.3 vehicles |

![Bar chart of the error of each method in 2025](docs/images/test_2025.png)

WAPE is the total size of the misses divided by the total traffic, so 9.89% means being off by about 10 vehicles for every 100 that passed.

- **The model's lead is real but small.** Gradient boosting beat "same hour last week" by 1.51 points (95% interval 1.37 to 1.68) and linear regression by 1.14 points (0.96 to 1.29).
- **It didn't win everywhere.** It beat last week's count in all 78 station directions, but linear regression did better in 13 of the quieter ones.
- **About a year of history is enough.** Training on 24 or 30 months instead of 12 barely changed the error.
- **A two-day count was worse than a full year, but not by much.** In a separate experiment on 37 of the stations, predicting 2023–2024 weekdays from two days in September 2022 gave a 13.2% error, against 12.0% using the road's whole 2022 history ([results](docs/short_count_results.md)).

## How the test was kept fair

- Each prediction uses only counts from at least 24 hours earlier.
- Settings were chosen on July–December 2024. The [test protocol](docs/test_protocol.md) was written and fingerprinted before any 2025 result was calculated, and the code refuses to run if that file changes.
- Stations are picked using 2022–2024 data only. An early version also looked at 2025, which leaked test information; fixing it changed four stations.
- After the test, I found that the planned intervals treated the two directions of a road as independent. I [recalculated them](docs/forecast_test_2025_station_bootstrap.md) by resampling whole stations, and those are the intervals above. The original record is unchanged.

## Limits

- The results describe these 39 roads in one test year. They were chosen for good data coverage, not at random.
- The model was never tested on Hayden Rowe Street, so nothing here predicts traffic there.
- It predicts vehicle counts, not congestion, and it doesn't know about weather, holidays or school calendars.

## Run it

Needs Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

The committed results can be checked right away. Tests that need the raw counts are skipped until you download them, about 1.2 GB:

```bash
python -m pipeline.download_tmas
python -m pipeline.run_all
```

The dashboard lets you pick a road and a day in 2025 and compare the prediction with what was counted. It needs Node.js 22 or newer.

```bash
cd web
npm ci
npm run dev
```

## What's here

| Folder | Contents |
|---|---|
| `pipeline/` | Download, station selection, models, final test and bootstrap |
| `datasets/` | Results, 2025 predictions and fingerprints of the source files |
| `docs/` | Rules and protocol written before scoring, plus result reports |
| `tests/` | Checks for leakage, missing data and whether saved results match |
| `web/` | React dashboard |

## Data source

Hourly counts come from the Federal Highway Administration's [Travel Monitoring Analysis System](https://www.fhwa.dot.gov/policyinformation/tables/tmasdata/) (TMAS), 2022–2025. The [federal data catalog](https://catalog.data.gov/dataset/tmas-data-program) lists TMAS as public U.S. government work.

*Developed as a self-directed project with AI-assisted (Claude) implementation, analysis, verification and documentation.*
