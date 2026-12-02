#!/usr/bin/env bash
# Upload src/ + configs/ as the PRIVATE Kaggle dataset <user>/zhen-src (create once, then version).
# Contains code only - never novel text. Kernels attach it via dataset_sources.
set -euo pipefail
cd "$(dirname "$0")/.."
USER=$(uv run python -c "import yaml;print(yaml.safe_load(open('configs/phase1.yaml'))['kaggle']['username'])")
SLUG=zhen-src
B=build/$SLUG
rm -rf "$B" && mkdir -p "$B"
rsync -a --exclude "__pycache__" src configs eval "$B/"
cat > "$B/dataset-metadata.json" <<JSON
{"title": "$SLUG", "id": "$USER/$SLUG", "licenses": [{"name": "other"}], "isPrivate": true}
JSON
MSG="${1:-code $(git rev-parse --short HEAD 2>/dev/null || date +%s)}"
if kaggle datasets status "$USER/$SLUG" >/dev/null 2>&1; then
  kaggle datasets version -p "$B" -m "$MSG" --dir-mode zip
else
  kaggle datasets create -p "$B" --dir-mode zip   # private by default (no --public, ever)
fi
