"""Helpers shared by every Kaggle kernel. Kernels stay thin and import from src/."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

WORKING = Path("/kaggle/working")
INPUT = Path("/kaggle/input")


def on_kaggle() -> bool:
    return INPUT.exists()


def add_code_to_path(dataset_slug: str = "zhen-src") -> Path:
    """Find the attached private code dataset and put its src/ on sys.path."""
    for cand in INPUT.glob(f"**/{dataset_slug}*"):
        if (cand / "src").is_dir():
            sys.path.insert(0, str(cand / "src"))
            return cand
    raise FileNotFoundError(f"code dataset {dataset_slug!r} not attached under {INPUT}")


def hf_token() -> str | None:
    """HF token from Kaggle Secrets (label HF_TOKEN) or env. Optional for public Apache models."""
    if tok := os.environ.get("HF_TOKEN"):
        return tok
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def pip_install(*pkgs: str) -> None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def gpu_report() -> dict:
    import torch

    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpus": [
            {"name": torch.cuda.get_device_name(i), "cc": ".".join(map(str, torch.cuda.get_device_capability(i))),
             "mem_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)}
            for i in range(torch.cuda.device_count())
        ],
    }
