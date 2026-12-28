"""Download FHWA TMAS continuous-count data for Massachusetts, 2022-2025.

Source: FHWA Travel Monitoring Analysis System (TMAS), Continuous Count Station data
https://www.fhwa.dot.gov/policyinformation/tables/tmasdata/

Each month is published as one zip for all states (about 26 MB). We keep only the
Massachusetts hourly volume file (MA_<MON>_<YEAR> (TMAS).VOL) and the 2024 station
file, in raw_public/tmas/ (kept out of git). Fingerprints go in
datasets/tmas_manifest.csv so anyone can check they have the same files.

    python -m pipeline.download_tmas
"""

import hashlib
import io
import urllib.request
import zipfile

import pandas as pd

from pipeline.paths import PROJECT_ROOT

BASE_URL = "https://www.fhwa.dot.gov/policyinformation/tables/tmasdata/"
TMAS_DIR = PROJECT_ROOT / "raw_public" / "tmas"
MANIFEST = PROJECT_ROOT / "datasets" / "tmas_manifest.csv"
YEARS = [2022, 2023, 2024, 2025]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
STATION_ZIP = "2024/2024_station_data.zip"


def month_zip(year: int, month: str) -> str:
    return f"{year}/{month}_{year}_ccs_data.zip"


def existing_file(member_prefix: str):
    """The saved file whose name starts with `member_prefix`, ignoring case (2025 files use 'Apr', not 'APR')."""
    for path in TMAS_DIR.glob("MA_*"):
        if path.name.lower().startswith(member_prefix.lower()):
            return path
    return None


def fetch_member(zip_path: str, member_prefix: str):
    """Download one zip and save the single member whose name starts with `member_prefix`."""
    request = urllib.request.Request(BASE_URL + zip_path, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=300) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    names = [n for n in archive.namelist() if n.lower().startswith(member_prefix.lower())]
    if len(names) != 1:
        raise ValueError(f"{zip_path}: expected one file starting {member_prefix!r}, found {names}")
    target = TMAS_DIR / names[0]
    target.write_bytes(archive.read(names[0]))
    return target


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    TMAS_DIR.mkdir(parents=True, exist_ok=True)
    wanted = [(month_zip(y, m), f"MA_{m}_{y} (TMAS).VOL", f"{y}-{MONTHS.index(m) + 1:02d}")
              for y in YEARS for m in MONTHS]
    wanted.append((STATION_ZIP, "MA_2024 (TMAS).STA", "stations-2024"))

    rows = []
    for zip_path, member, period in wanted:
        path = existing_file(member) or fetch_member(zip_path, member)
        rows.append({"period": period, "file": path.name, "source_url": BASE_URL + zip_path,
                     "bytes": path.stat().st_size, "sha256": sha256(path)})
        print(f"{period}: {path.name}")
    pd.DataFrame(rows).to_csv(MANIFEST, index=False)
    print(f"Wrote {MANIFEST.relative_to(PROJECT_ROOT)} ({len(rows)} files)")


if __name__ == "__main__":
    main()
