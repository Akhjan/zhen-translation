"""Load configs/phase1.yaml from the repo, or from the attached code dataset on Kaggle."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


@lru_cache
def load_config(path: str | os.PathLike | None = None) -> dict:
    p = Path(path) if path else REPO_ROOT / "configs" / "phase1.yaml"
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)
