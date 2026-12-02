"""Refuse to push anything that isn't private. Run before every `kaggle kernels push`."""
import json
import sys
from pathlib import Path

bad = [p for p in Path("kaggle").glob("*/kernel-metadata.json") if json.loads(p.read_text()).get("is_private") is not True]
if bad:
    sys.exit(f"NOT PRIVATE: {bad}")
print("all kernels private")
