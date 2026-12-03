"""COMET scoring, run as a separate process after generation (unbabel-comet pins its own deps).

    python comet_score.py outputs.jsonl results_comet.json --systems base finetuned [--qe [--kiwi model.ckpt]]

Reference-based: Unbabel/wmt22-comet-da (Apache-2.0) against `reference` (Gemini).
Reference-free (--qe): Unbabel/wmt22-cometkiwi-da (gated, CC BY-NC-SA: accept on HF + HF_TOKEN) for
every system including `reference` itself.
Segments are whole chunks (3-8 paragraphs), markers stripped.
"""
import json
import os
import re
import sys
from pathlib import Path

GPUS = int(os.environ.get("COMET_GPUS", "1"))   # 0 = CPU (e.g. on the Mac)
WORKERS = {"num_workers": 1} if GPUS == 0 else {}   # COMET on macOS forces a fork context, needs >=1 worker


def strip(t: str) -> str:
    t = re.sub(r"^\s*\[TL note:.*$", "", t or "", flags=re.MULTILINE)
    return re.sub(r"\s*⟦\d+⟧\s*", " ", t).strip()


def main():
    src, dst, *rest = sys.argv[1:]
    qe = "--qe" in rest
    kiwi_ckpt = rest[rest.index("--kiwi") + 1] if "--kiwi" in rest else None
    systems = []
    if "--systems" in rest:
        for x in rest[rest.index("--systems") + 1:]:
            if x.startswith("--"):
                break
            systems.append(x)
    rows = [json.loads(line) for line in Path(src).read_text(encoding="utf-8").rstrip("\n").split("\n")]
    rows = [r for r in rows if r.get("set") != "spans"]
    from comet import download_model, load_from_checkpoint

    out = {}
    model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    for s in systems:
        data = [{"src": strip(r["source"]), "mt": strip(r[s]), "ref": strip(r["reference"])} for r in rows]
        pred = model.predict(data, batch_size=16, gpus=GPUS, progress_bar=False, **WORKERS)
        out[f"comet_ref/{s}"] = per_set(rows, pred.scores)
    if qe:
        try:
            kiwi = load_from_checkpoint(kiwi_ckpt or download_model("Unbabel/wmt22-cometkiwi-da"))
            for s in [*systems, "reference"]:
                data = [{"src": strip(r["source"]), "mt": strip(r[s])} for r in rows]
                pred = kiwi.predict(data, batch_size=16, gpus=GPUS, progress_bar=False, **WORKERS)
                out[f"comet_qe/{s}"] = per_set(rows, pred.scores)
        except Exception as e:  # noqa: BLE001  gated model without access: report, don't fail
            out["comet_qe_error"] = repr(e)[:300]
    Path(dst).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def per_set(rows, scores):
    agg = {}
    for r, sc in zip(rows, scores):
        agg.setdefault(r["set"], []).append(sc)
    return {k: round(sum(v) / len(v), 4) for k, v in agg.items()}


if __name__ == "__main__":
    main()
