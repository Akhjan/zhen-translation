"""The evaluation prompts, shared by the Kaggle eval kernel and local (llama.cpp) runs.

rows: {"set": test|test_novel|spans, "messages": [user], "source", "reference", + "idx"/"meta" or "id"}
"""
from __future__ import annotations

import json
from pathlib import Path

from prompt import Bible, Pair, build_messages


def build_eval_rows(data: Path, span_bible: str = "biology_guy.draft.json") -> tuple[list[dict], list[dict]]:
    """data = the zhen-data root (examples/, eval/, bibles/). Returns (rows, spans)."""
    rows = []
    for split in ("test", "test_novel"):
        for k, line in enumerate((data / "examples" / f"{split}.jsonl").read_text(encoding="utf-8").rstrip("\n").split("\n")):
            ex = json.loads(line)
            rows.append({"set": split, "idx": k, "meta": ex["meta"], "messages": ex["messages"][:1],
                         "source": ex["messages"][0]["content"].split("【待翻译文本】")[-1].strip(),
                         "reference": ex["messages"][1]["content"]})
    spans = [json.loads(x) for x in (data / "eval" / "hard_spans.jsonl").read_text(encoding="utf-8").rstrip("\n").split("\n")]
    bible = Bible.model_validate_json((data / "bibles" / span_bible).read_text(encoding="utf-8"))
    for it in spans:
        msgs = build_messages(bible, [it["source"]], [Pair(w["zh"], w["en"]) for w in it["window"]],
                              allow_tl_notes=False)
        rows.append({"set": "spans", "id": it["id"], "messages": msgs, "source": it["source"],
                     "reference": it.get("reference") or ""})
    return rows, spans


def structural_stats(rows: list[dict], spans: list[dict], systems: list[str]) -> dict:
    """Hard-span checklist + marker completeness + length vs reference, per system."""
    from score_spans import score

    from prompt import parse_output

    res: dict = {}
    span_rows = {r["id"]: r for r in rows if r["set"] == "spans"}
    for name in systems:
        trans = [parse_output(span_rows[it["id"]][name], 1).paragraphs[0] for it in spans]
        sc = score(spans, trans)
        res[f"spans/{name}"] = {k: v for k, v in sc.items() if k != "rows"}
        res[f"spans/{name}/fails"] = [(x["id"], (x["translation"] or "")[:200]) for x in sc["rows"] if x["final"] != "pass"]
        for split in ("test", "test_novel"):
            sel = [r for r in rows if r["set"] == split]
            complete = sum(parse_output(r[name], r["meta"]["n_par"]).complete for r in sel)
            ratio = sum(len(r[name]) for r in sel) / max(1, sum(len(r["reference"]) for r in sel))
            res[f"{split}/{name}"] = {"markers_complete": round(complete / len(sel), 3),
                                      "len_vs_reference": round(ratio, 3)}
    return res
