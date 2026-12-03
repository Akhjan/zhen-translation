"""Consistency test on the Mac (llama.cpp): translate consecutive chapters chunk by chunk, the window built from
the model's OWN previous output (real use), once per bible variant, then measure bible adherence.

    uv run python eval/consistency_local.py --bible zh=data/bibles_zh/x.draft.json par=data/bibles/x.draft.json \
        --no-bible --out data/eval_consistency

Adherence for bible B: over every occurrence of a B entry's Chinese in a source paragraph, the share of
output paragraphs containing B's English. Every run is scored against every bible given, so the no-bible
run shows the baseline.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from build_examples import chunk_chapter
from local_llm import DEFAULT_GGUF, LocalLLM
from prompt import Bible, Pair, build_messages, parse_output


def translate(llm, chapters: list[dict], bible: Bible | None) -> list[dict]:
    plans = [[c for _, c in chunk_chapter(ch["pairs"], random.Random(ch["chapter"]))] for ch in chapters]
    windows: list[list[Pair]] = [[] for _ in chapters]
    rows, step = [], 0
    while True:
        todo = [(ci, plans[ci][step]) for ci in range(len(chapters)) if step < len(plans[ci])]
        if not todo:
            return rows
        msgs = [build_messages(bible, [p.zh for p in chunk], windows[ci][-3:], allow_tl_notes=False)
                for ci, chunk in todo]
        for (ci, chunk), text in zip(todo, llm.chat_many(msgs, max_tokens=1024)):
            paras = parse_output(text, len(chunk)).paragraphs
            windows[ci] += [Pair(p.zh, en or "") for p, en in zip(chunk, paras)]
            rows.append({"chapter": chapters[ci]["chapter"], "step": step, "source": [p.zh for p in chunk],
                         "reference": [p.en for p in chunk], "paragraphs": paras})
        step += 1


def adherence(rows: list[dict], bible: Bible) -> dict:
    res = {}
    for kind, entries in (("names", bible.names), ("terms", bible.terms), ("address", bible.style.address)):
        n = hit = 0
        for r in rows:
            for zh, en in zip(r["source"], r["paragraphs"]):
                for e in entries:
                    if e.zh in zh:
                        n += 1
                        hit += e.en.lower() in (en or "").lower()
        res[kind] = f"{hit}/{n} = {hit / max(1, n):.1%}"
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chapters", type=Path, default=ROOT / "data/examples/consistency.jsonl")
    ap.add_argument("--bible", nargs="+", default=[], help="name=path ...")
    ap.add_argument("--no-bible", action="store_true")
    ap.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--out", type=Path, default=ROOT / "data/eval_consistency")
    a = ap.parse_args()
    chapters = [json.loads(x) for x in a.chapters.read_text(encoding="utf-8").rstrip("\n").split("\n")]
    bibles = {k: Bible.model_validate_json(Path(v).read_text(encoding="utf-8"))
              for k, v in (s.split("=", 1) for s in a.bible)}
    runs = {**{k: b for k, b in bibles.items()}, **({"no_bible": None} if a.no_bible else {})}
    a.out.mkdir(parents=True, exist_ok=True)
    report = {}
    with LocalLLM(a.gguf) as llm:
        for name, b in runs.items():
            rows = translate(llm, chapters, b)
            with open(a.out / f"{name}.jsonl", "w", encoding="utf-8") as fh:
                fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            report[name] = {f"vs_{k}": adherence(rows, bb) for k, bb in bibles.items()}
            print(name, json.dumps(report[name], ensure_ascii=False), flush=True)
    (a.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
