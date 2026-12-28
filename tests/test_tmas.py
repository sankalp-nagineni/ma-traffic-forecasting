"""Checks for the FHWA TMAS loader (pipeline/tmas.py).

The first tests use two tiny hand-made files, one in each format, so the numbers
can be checked by eye. The last tests run on the real downloaded files.
"""

import pandas as pd
import pytest

from pipeline.download_tmas import MANIFEST, TMAS_DIR, sha256
from pipeline.tmas import HOURS, hourly_volume, read_vol, vol_files
from tests.conftest import requires_tmas

OLD_HEADER = "record_type|state_code|f_system|station_id|travel_dir|travel_lane|year_record|month_record|day_record|day_of_week|" + "|".join(HOURS) + "|restrictions"
NEW_HEADER = "Record_Type|State_Code|F_System|Station_Id|Travel_Dir|Travel_Lane|Year_Record|Month_Record|Day_Record|Day_of_Week|Restrictions|Time_Increment|" + "|".join(h.title() for h in HOURS)


def hours(start):
    """24 counts: start, start+1, ... so each hour is easy to recognise."""
    return "|".join(str(start + h) for h in range(24))


@pytest.fixture
def old_file(tmp_path):
    # Station 000123, northbound (1), two lanes, Sunday 1 Sep 2024 (TMAS day 1 = Sunday)
    path = tmp_path / "old.VOL"
    path.write_text("\n".join([OLD_HEADER,
                               f"V|25|3U|000123|1|1|2024|9|1|1|{hours(10)}|",
                               f"V|25|3U|000123|1|2|2024|9|1|1|{hours(100)}|"]) + "\n")
    return path


@pytest.fixture
def new_file(tmp_path):
    # Same station, Wednesday 9 Apr 2025 (TMAS day 4), one lane, 2025 format
    path = tmp_path / "new.VOL"
    path.write_text("\n".join([NEW_HEADER, f"3|25|14|000123|1|1|2025|4|9|4|||{hours(0)}"]) + "\n")
    return path


def test_both_formats_give_the_same_columns(old_file, new_file):
    assert list(read_vol(old_file).columns) == list(read_vol(new_file).columns)


def test_lanes_are_added_and_hours_become_timestamps(old_file):
    hourly = hourly_volume(read_vol(old_file))
    assert len(hourly) == 24                                    # one direction, one day
    first = hourly.iloc[0]
    assert first.timestamp == pd.Timestamp("2024-09-01 00:00")
    assert first.volume == 10 + 100                             # lane 1 + lane 2
    assert hourly.iloc[17].timestamp == pd.Timestamp("2024-09-01 17:00")
    assert hourly.iloc[17].volume == 27 + 117


def test_wrong_day_of_week_is_refused(tmp_path):
    path = tmp_path / "bad.VOL"
    path.write_text(OLD_HEADER + f"\nV|25|3U|000123|1|1|2024|9|1|2|{hours(0)}|\n")   # 1 Sep 2024 was a Sunday, not Monday
    with pytest.raises(ValueError, match="day_of_week"):
        read_vol(path)


@pytest.mark.parametrize("bad, message", [("", "blank"), ("-5", "negative"), ("abc", "blank")])
def test_bad_counts_are_refused(tmp_path, bad, message):
    counts = hours(0).split("|")
    counts[8] = bad
    path = tmp_path / "bad.VOL"
    path.write_text(OLD_HEADER + "\nV|25|3U|000123|1|1|2024|9|1|1|" + "|".join(counts) + "|\n")
    with pytest.raises(ValueError, match=message):
        read_vol(path)


def test_duplicate_records_are_refused(old_file):
    records = read_vol(old_file)
    with pytest.raises(ValueError, match="duplicate"):
        hourly_volume(pd.concat([records, records.iloc[[0]]]))


# --- Real downloaded files ------------------------------------------------------------

@requires_tmas
def test_all_48_months_present_and_unchanged():
    manifest = pd.read_csv(MANIFEST)
    assert len(vol_files()) == 48
    for row in manifest.itertuples():
        assert sha256(TMAS_DIR / row.file) == row.sha256, row.file


@requires_tmas
def test_one_real_month_reads_cleanly():
    september = next(p for p in vol_files() if "SEP_2024" in p.name.upper())
    records = read_vol(september)
    assert records.date.min() == pd.Timestamp("2024-09-01")
    assert records.date.max() == pd.Timestamp("2024-09-30")
    assert records.station_id.nunique() > 200
