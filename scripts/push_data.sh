#!/usr/bin/env bash
# Upload data/examples (+ bibles) as the PRIVATE Kaggle dataset <user>/zhen-data (create once, then version).
# Contains copyrighted novel text: private only, never --public.
set -euo pipefail
cd "$(dirname "$0")/.."
USER=$(uv run python -c "import yaml;print(yaml.safe_load(open('configs/phase1.yaml'))['kaggle']['username'])")
SLUG=zhen-data
B=build/$SLUG
rm -rf "$B" && mkdir -p "$B/examples" "$B/bibles" "$B/eval"
cp data/examples/*.jsonl data/examples/stats.json "$B/examples/"
cp data/bibles/*.draft.json "$B/bibles/"
cp data/eval/hard_spans.jsonl "$B/eval/"
cat > "$B/dataset-metadata.json" <<JSON
{"title": "$SLUG", "id": "$USER/$SLUG", "licenses": [{"name": "other"}], "isPrivate": true}
JSON
MSG="${1:-data $(date +%Y%m%d-%H%M)}"
if kaggle datasets status "$USER/$SLUG" >/dev/null 2>&1; then
  kaggle datasets version -p "$B" -m "$MSG" --dir-mode zip
else
  kaggle datasets create -p "$B" --dir-mode zip   # private by default (no --public, ever)
fi
