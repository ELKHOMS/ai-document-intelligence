"""Paths and settings."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SAMPLES_DIR = DATA_DIR / "samples"
DB_URL = os.environ.get("DOCINTEL_DB", f"sqlite:///{(DATA_DIR / 'docintel.db').as_posix()}")
MAX_FILE_MB = 20
MAX_PAGES = 30
MIN_TEXT_CHARS_PER_PAGE = 40  # below this a PDF page is treated as scanned and sent to OCR
LOW_CONFIDENCE = 0.75  # fields below this go to the review queue
