"""Hard-span checklist scoring: automatic regex checks, optional LLM judge.

    uv run python eval/score_spans.py data/eval/hard_spans.jsonl --system reference
    uv run python eval/score_spans.py data/eval/hard_spans.jsonl --outputs outputs.jsonl --system finetuned \
        [--judge openai:gpt-6.1-terra]

`outputs.jsonl` rows: {"id": <item id>, "<system>": "<translation of that paragraph>"}.
Automatic verdict: pass if any `accept` regex matches and no `reject` regex matches; items with no
`accept` patterns are judge-only. The judge (any Teacher backend) answers PASS/FAIL for every item.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

JUDGE_PROMPT = """You are checking one hard spot in a Chinese->English web-novel translation.
Chinese paragraph: {source}
Hard span: {span} (category: {category})
Expected handling: {expected_handling}
English translation of the paragraph: {translation}

Does the translation handle the hard span as expected? Answer with PASS or FAIL on the first line,
then one short sentence why."""


def auto_check(item: dict, translation: str | None) -> str:
    if not translation:
        return "fail"
    if not item["accept"]:
        return "judge"
    t = translation
    ok = any(re.search(p, t, re.IGNORECASE | re.DOTALL) for p in item["accept"])
    bad = any(re.search(p, t, re.IGNORECASE | re.DOTALL) for p in item["reject"])
    return "pass" if ok and not bad else "fail"


def judge(items: list[dict], translations: list[str | None], teacher) -> list[str | None]:
    prompts = [JUDGE_PROMPT.format(translation=t or "(missing)", **{k: it[k] for k in
               ("source", "span", "category", "expected_handling")}) for it, t in zip(items, translations)]
    out = []
    for r in teacher.complete_batch(prompts, max_tokens=80, temperature=0.0):
        first = (r or "").strip().split("\n")[0].upper()
        out.append("pass" if first.startswith("PASS") else "fail" if first.startswith("FAIL") else None)
    return out


def score(items: list[dict], translations: list[str | None], teacher=None) -> dict:
    autos = [auto_check(it, t) for it, t in zip(items, translations)]
    judged = judge(items, translations, teacher) if teacher else [None] * len(items)
    by_cat: dict[str, Counter] = defaultdict(Counter)
    rows = []
    for it, t, a, j in zip(items, translations, autos, judged):
        final = j if j is not None else a
        by_cat[it["category"]][final] += 1
        rows.append({"id": it["id"], "category": it["category"], "auto": a, "judge": j, "final": final,
                     "translation": t})
    total = Counter(r["final"] for r in rows)
    return {"pass_rate": round(total["pass"] / len(rows), 3), "counts": dict(total),
            "by_category": {c: f"{v['pass']}/{sum(v.values())}" for c, v in sorted(by_cat.items())}, "rows": rows}


def main(argv=None):
    from teacher import make_teacher

    ap = argparse.ArgumentParser()
    ap.add_argument("items", type=Path)
    ap.add_argument("--outputs", type=Path, help="jsonl with id + system column; omit to score `reference`")
    ap.add_argument("--system", default="reference")
    ap.add_argument("--judge", help="e.g. openai:gpt-6.1-terra (needs OPENAI_API_KEY)")
    a = ap.parse_args(argv)
    items = [json.loads(line) for line in a.items.open(encoding="utf-8")]
    if a.outputs:
        outs = {r["id"]: r.get(a.system) for r in map(json.loads, a.outputs.open(encoding="utf-8"))}
        trans = [outs.get(it["id"]) for it in items]
    else:
        trans = [it.get(a.system) for it in items]
    teacher = None
    if a.judge:
        kind, model = a.judge.split(":", 1)
        teacher = make_teacher(kind, model=model)
    res = score(items, trans, teacher)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2, ensure_ascii=False))
    for r in res["rows"]:
        if r["final"] != "pass":
            print(f"  {r['final']:5} {r['id']:30} {(r['translation'] or '')[:140]}")


if __name__ == "__main__":
    main()
