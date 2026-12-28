"""Shared test settings.

The FHWA TMAS files (raw_public/tmas/, about 200 MB) are kept out of git because of their
size. Tests that need them are marked `requires_tmas` and are skipped until
`python -m pipeline.download_tmas` has fetched them. The tests that check the committed
results still run in a fresh clone.
"""

import pytest

from pipeline.download_tmas import TMAS_DIR

TMAS_PRESENT = TMAS_DIR.is_dir() and any(TMAS_DIR.glob("MA_*.VOL"))

requires_tmas = pytest.mark.skipif(
    not TMAS_PRESENT,
    reason="TMAS files not present in raw_public/tmas/ (run python -m pipeline.download_tmas)",
)
