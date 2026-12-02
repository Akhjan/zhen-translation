"""Join eval/hard_spans.spec.json with the chapter text -> data/eval/hard_spans.jsonl (gitignored).

    uv run python eval/make_hard_spans.py

Output rows follow the spec format {source, span, category, expected_handling} plus id, accept/reject
checks and the window (previous paragraphs + their Gemini translations) needed to build the prompt.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from novelflow_loader import slugify

spec = json.loads((ROOT / "eval/hard_spans.spec.json").read_text(encoding="utf-8"))
corpus = ROOT / "data/corpus" / f"{slugify(spec['novel'])}.jsonl"
chapter = next(c for c in map(json.loads, corpus.open(encoding="utf-8")) if c["chapter"] == spec["chapter"])
by_i = {p["i"]: p for p in chapter["pairs"]}
zh_all = [ln.strip() for ln in re.split(r"\n+", (ROOT / spec["sample_zh"]).read_text(encoding="utf-8")) if ln.strip()][1:]
out = ROOT / "data/eval/hard_spans.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", encoding="utf-8") as fh:
    for it in spec["items"]:
        src = zh_all[it["para"]]
        assert it["span"].replace("，", "") in src.replace("，", "") or it["span"] in src, (it["id"], src[:60])
        window = [{"zh": by_i[k]["zh"], "en": by_i[k]["en"]} for k in range(it["para"] - 3, it["para"]) if k in by_i]
        row = {"id": it["id"], "novel": spec["novel"], "chapter": spec["chapter"], "para": it["para"],
               "source": src, "span": it["span"], "category": it["category"],
               "expected_handling": it["expected_handling"], "accept": it["accept"], "reject": it["reject"],
               "window": window, "reference": by_i.get(it["para"], {}).get("en")}
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"wrote {len(spec['items'])} items -> {out}")
