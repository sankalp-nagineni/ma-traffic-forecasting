"""Read FHWA TMAS hourly volume files into one tidy table.

A .VOL file has one row per station, direction, lane and day, with 24 columns
hour_00 ... hour_23 (vehicles counted in that hour). Two formats exist:

- 2022-2024: lowercase headers, record type 'V'
- 2025:      capitalised headers, record type '3', plus 'Restrictions' and 'Time_Increment'

`read_vol` turns either format into the same columns. `hourly_volume` adds the
lanes together and returns one row per station, direction and hour:

    station_id, direction, timestamp, volume

Directions are TMAS codes: 1 = north, 3 = east, 5 = south, 7 = west.
"""

import pandas as pd

from pipeline.download_tmas import TMAS_DIR

HOURS = [f"hour_{h:02d}" for h in range(24)]
KEYS = ["station_id", "travel_dir", "travel_lane", "year_record", "month_record", "day_record", "day_of_week"]


def read_vol(path) -> pd.DataFrame:
    """One .VOL file -> one row per station, direction, lane and day, with integer hour columns."""
    raw = pd.read_csv(path, sep="|", dtype=str)
    raw.columns = raw.columns.str.strip().str.lower()
    missing = set(KEYS + HOURS) - set(raw.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")

    records = raw[KEYS + HOURS].copy()
    counts = records[HOURS].apply(pd.to_numeric, errors="coerce")
    if counts.isna().any().any():
        raise ValueError(f"{path}: blank or non-numeric hourly counts")
    if (counts < 0).any().any():
        raise ValueError(f"{path}: negative hourly counts")
    records[HOURS] = counts.astype(int)

    records["date"] = pd.to_datetime({"year": records.year_record.astype(int),
                                      "month": records.month_record.astype(int),
                                      "day": records.day_record.astype(int)})
    # TMAS day_of_week: 1 = Sunday ... 7 = Saturday. pandas: Monday = 0 ... Sunday = 6.
    expected = (records.date.dt.dayofweek + 1) % 7 + 1
    if not (expected == records.day_of_week.astype(int)).all():
        raise ValueError(f"{path}: day_of_week does not match the date")
    return records.drop(columns=["year_record", "month_record", "day_record", "day_of_week"])


def hourly_volume(records: pd.DataFrame) -> pd.DataFrame:
    """Add lanes together, then reshape to one row per station, direction and hour."""
    if records.duplicated(["station_id", "travel_dir", "travel_lane", "date"]).any():
        raise ValueError("duplicate station/direction/lane/date records")
    by_direction = records.groupby(["station_id", "travel_dir", "date"], as_index=False)[HOURS].sum()
    long = by_direction.melt(id_vars=["station_id", "travel_dir", "date"], value_vars=HOURS,
                             var_name="hour", value_name="volume")
    long["timestamp"] = long.date + pd.to_timedelta(long.hour.str[-2:].astype(int), unit="h")
    long = long.rename(columns={"travel_dir": "direction"})
    return (long[["station_id", "direction", "timestamp", "volume"]]
            .sort_values(["station_id", "direction", "timestamp"]).reset_index(drop=True))


def vol_files() -> list:
    return sorted(TMAS_DIR.glob("MA_*.VOL"))


def file_year(path) -> int:
    """'MA_SEP_2024 (TMAS).VOL' -> 2024"""
    return int(path.name.split("_")[2][:4])


def load_all(station_ids=None, before=None) -> pd.DataFrame:
    """Every downloaded month, optionally only some stations, as one hourly table.

    `before` (a date): files from that year on are not even read, and any row on or
    after that date is dropped, so the test period cannot reach the model.
    """
    before = None if before is None else pd.Timestamp(before)
    parts = []
    for path in vol_files():
        if before is not None and file_year(path) >= before.year:
            continue
        records = read_vol(path)
        if before is not None:
            records = records[records.date < before]
        if station_ids is not None:
            records = records[records.station_id.isin(station_ids)]
        parts.append(records)
    return hourly_volume(pd.concat(parts, ignore_index=True))
