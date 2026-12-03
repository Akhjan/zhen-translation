"""Run the eval prompts through llama.cpp (llama-server) on the Mac, one GGUF at a time.

    uv run python eval/local_generate.py --gguf f16=data/gguf/x-f16.gguf q4=data/gguf/x-Q4_K_M.gguf \
        --merge data/kaggle/eval/outputs.jsonl --out data/eval_local/outputs.jsonl

Each system name becomes a column in the output rows (merged with an earlier outputs.jsonl if given,
matched on set+idx/id), plus results.json with the checklist/marker stats and timing.
Greedy decoding, same settings as the Kaggle eval (max_tokens 1024, repetition penalty 1.05).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "eval")]
from eval_rows import build_eval_rows, structural_stats

SERVER = ROOT / "data/tools/llama.cpp/build/bin/llama-server"


def key(r: dict) -> tuple:
    return (r["set"], r.get("idx", r.get("id")))


def post(port: int, payload: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as fh:
        return json.loads(fh.read())


def run_model(gguf: Path, rows: list[dict], port: int, parallel: int) -> tuple[list[str], dict]:
    ctx = 4096 * parallel
    proc = subprocess.Popen([str(SERVER), "-m", str(gguf), "--port", str(port), "-c", str(ctx), "-np", str(parallel),
                             "-ngl", "99", "--jinja", "--no-webui"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(240):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as fh:
                    if fh.status == 200:
                        break
            except OSError:
                time.sleep(0.5)
        else:
            raise RuntimeError("llama-server did not start")

        def one(r):
            out = post(port, {"messages": r["messages"], "temperature": 0, "max_tokens": 1024,
                              "repeat_penalty": 1.05})
            return out["choices"][0]["message"]["content"], out["usage"]["completion_tokens"]

        t0 = time.time()
        with ThreadPoolExecutor(parallel) as ex:
            res = list(ex.map(one, rows))
        dt = time.time() - t0
        ntok = sum(n for _, n in res)
        return [t for t, _ in res], {"gen_s": round(dt, 1), "tokens": ntok, "agg_tok_per_s": round(ntok / dt, 1)}
    finally:
        proc.terminate()
        proc.wait()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", nargs="+", required=True, help="name=path ...")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--merge", type=Path, help="earlier outputs.jsonl to add columns to")
    ap.add_argument("--out", type=Path, default=ROOT / "data/eval_local/outputs.jsonl")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--limit", type=int, default=0, help="first N rows only (smoke test)")
    a = ap.parse_args(argv)

    rows, spans = build_eval_rows(a.data)
    if a.merge:
        prev = {key(r): r for r in map(json.loads, a.merge.read_text(encoding="utf-8").rstrip("\n").split("\n"))}
        for r in rows:
            r.update({k: v for k, v in prev.get(key(r), {}).items() if k not in r})
    if a.limit:
        rows = rows[:a.limit]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    systems = []
    for spec in a.gguf:
        name, path = spec.split("=", 1)
        texts, stats = run_model(Path(path), rows, a.port, a.parallel)
        for r, t in zip(rows, texts):
            r[name] = t
        res[f"gen/{name}"] = {"gguf": path, **stats}
        systems.append(name)
        print(name, stats, flush=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "messages"}, ensure_ascii=False) + "\n")
    if not a.limit:
        res.update(structural_stats(rows, spans, systems))
    (a.out.parent / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("/fails")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
