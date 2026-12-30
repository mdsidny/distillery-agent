"""Where everything lives. Every path can be overridden with an environment variable, so a teammate
can keep the 419 MB checkpoint or the databases somewhere else without editing code."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _path(env: str, default: Path) -> Path:
    value = os.environ.get(env)
    return Path(value).expanduser() if value else default


DATA = _path("DISTILLERY_DATA_DIR", ROOT / "data")
LABELS = DATA / "labels" / "teacher_full.jsonl"
HEADLINES_CSV = _path("DISTILLERY_HEADLINES_CSV", DATA / "samples" / "fnspid_clean_48040_seed42.csv")
CHECKPOINT = _path("DISTILLERY_CHECKPOINT", ROOT / "checkpoints" / "student")

# Runtime state. All under data/, which is git-ignored, so none of it can be committed by accident.
NEWS_DB = _path("DISTILLERY_NEWS_DB", DATA / "news.sqlite")
MEMORY_DB = _path("DISTILLERY_MEMORY_DB", DATA / "memory.sqlite")
INDEX_DIR = _path("DISTILLERY_INDEX_DIR", DATA / "index")
EVAL_CACHE = DATA / "eval"

# Small, committed: the calibration fitted for one exact checkpoint (checked by sha256).
CALIBRATION = ROOT / "distillery_agent" / "calibration.json"
RESULTS = ROOT / "results"
ENV_FILE = _path("DISTILLERY_ENV", ROOT / ".env")
