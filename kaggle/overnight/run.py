"""Overnight batch on Kaggle (2x T4): one queue slot, several independent phases.

Each phase runs in its own subprocess (`run.py <phase>`), so a crash or a stuck vLLM in one phase
cannot take down the others, and GPU memory is fully released between phases.

  teacher      Hy-MT3-7B (TP=2) on the eval prompts (test, test_novel, spans)   -> teacher_outputs.jsonl
  merge        LoRA from zhen-train-student merged into the 1.8B (CPU)          -> merged/
  consistency  10 consecutive held-out chapters translated chunk by chunk, the window built from the
               model's OWN previous output (real use); base & finetuned x bible / no bible
                                                                                -> consistency_outputs.jsonl
  pool         base 1.8B on every unaugmented train chunk (pool.jsonl), resumable, time-capped
                                                                                -> pool_base.jsonl
  qe           CometKiwi per segment for pool targets vs base output; COMET + Kiwi for the teacher
                                                                                -> pool_qe.jsonl, teacher_comet.json
status.json records each phase's outcome and duration.
"""
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
VLLM = "0.33.0"
POOL_DEADLINE_H = 8.0          # stop pool generation after this many hours since kernel start
T_START_FILE = WORK / ".t_start"


def find(pattern: str) -> Path:
    return next(Path("/kaggle/input").glob(pattern))


def setup_paths():
    code = find("**/src/kaggle_env.py").parent.parent
    sys.path[:0] = [str(code / "src"), str(code / "eval")]
    return code, find("**/examples/test.jsonl").parent.parent


def write_jsonl(path: Path, rows, mode="w"):
    with open(path, mode, encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def make_llm(model: str, tp: int, max_len: int = 4096, mem: float = 0.88):
    from vllm import LLM
    return LLM(model=model, dtype="float16", tensor_parallel_size=tp, max_model_len=max_len,
               gpu_memory_utilization=mem, enable_prefix_caching=True)


def greedy(max_tokens=1024):
    from vllm import SamplingParams
    return SamplingParams(temperature=0.0, max_tokens=max_tokens, repetition_penalty=1.05)


# ------------------------------------------------------------------ phases


def phase_teacher():
    code, data = setup_paths()
    from eval_rows import build_eval_rows, structural_stats

    from config import load_config
    cfg = load_config(code / "configs" / "phase1.yaml")
    rows, spans = build_eval_rows(data)
    llm = make_llm(cfg["teacher"]["id"], tp=2, mem=0.90)
    t0 = time.time()
    outs = llm.chat([r["messages"] for r in rows], greedy())
    for r, o in zip(rows, outs):
        r["teacher"] = o.outputs[0].text
    write_jsonl(WORK / "teacher_outputs.jsonl", [{k: v for k, v in r.items() if k != "messages"} for r in rows])
    st = structural_stats(rows, spans, ["teacher"])
    st["gen_s"] = round(time.time() - t0, 1)
    st["tokens"] = sum(len(o.outputs[0].token_ids) for o in outs)
    (WORK / "teacher_results.json").write_text(json.dumps(st, indent=2, ensure_ascii=False))


def phase_merge():
    code, _ = setup_paths()
    from config import load_config
    sid = load_config(code / "configs" / "phase1.yaml")["student"]["id"]
    lora = next(Path("/kaggle/input").glob("**/lora_final/adapter_config.json")).parent
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = AutoModelForCausalLM.from_pretrained(sid, torch_dtype=torch.float16, device_map="cpu")
    m = PeftModel.from_pretrained(base, str(lora)).merge_and_unload()
    m.save_pretrained(str(WORK / "merged"), safe_serialization=True)
    AutoTokenizer.from_pretrained(sid).save_pretrained(str(WORK / "merged"))


def phase_consistency():
    code, data = setup_paths()
    from build_examples import chunk_chapter
    from config import load_config
    from novelflow_loader import slugify
    from prompt import Bible, Pair, build_messages, parse_output
    sid = load_config(code / "configs" / "phase1.yaml")["student"]["id"]
    chapters = [json.loads(x) for x in (data / "examples" / "consistency.jsonl").read_text(encoding="utf-8").rstrip("\n").split("\n")]
    bible = Bible.model_validate_json((data / "bibles" / f"{slugify(chapters[0]['novel'])}.draft.json").read_text(encoding="utf-8"))
    # fixed chunking (same for every system); references kept for scoring
    plans = []
    for ch in chapters:
        chunks = chunk_chapter(ch["pairs"], random.Random(ch["chapter"]))
        plans.append([(c, [p.en for p in c]) for _, c in chunks])
    out_rows = []
    for model_name, path in (("base", sid), ("finetuned", str(WORK / "merged"))):
        if model_name == "finetuned" and not (WORK / "merged" / "config.json").exists():
            continue
        llm = make_llm(path, tp=1, mem=0.85)
        for cond in ("bible", "no_bible"):
            b = bible if cond == "bible" else None
            windows: list[list] = [[] for _ in chapters]   # model's own previous (zh, en) pairs
            step = 0
            while True:
                todo = [(ci, plans[ci][step]) for ci in range(len(chapters)) if step < len(plans[ci])]
                if not todo:
                    break
                msgs = [build_messages(b, [p.zh for p in chunk], windows[ci][-3:], allow_tl_notes=False)
                        for ci, (chunk, _) in todo]
                outs = llm.chat(msgs, greedy())
                for (ci, (chunk, ref)), o in zip(todo, outs):
                    text = o.outputs[0].text
                    paras = parse_output(text, len(chunk)).paragraphs
                    for p, en in zip(chunk, paras):
                        windows[ci].append(Pair(p.zh, en or ""))
                    out_rows.append({"system": model_name, "cond": cond, "chapter": chapters[ci]["chapter"],
                                     "step": step, "source": [p.zh for p in chunk], "reference": ref,
                                     "output": text, "paragraphs": paras})
                step += 1
            write_jsonl(WORK / "consistency_outputs.jsonl", out_rows)
        del llm
        import gc

        import torch
        gc.collect()
        torch.cuda.empty_cache()


def phase_pool():
    code, data = setup_paths()
    from config import load_config
    sid = load_config(code / "configs" / "phase1.yaml")["student"]["id"]
    t_start = float(T_START_FILE.read_text())
    out = WORK / "pool_base.jsonl"
    done = sum(1 for _ in out.open(encoding="utf-8")) if out.exists() else 0
    lines = (data / "examples" / "pool.jsonl").read_text(encoding="utf-8").rstrip("\n").split("\n")
    llm = make_llm(sid, tp=1, mem=0.88)
    batch = 2000
    for k in range(done, len(lines), batch):
        if time.time() - t_start > POOL_DEADLINE_H * 3600:
            print(f"pool: deadline reached at {k}/{len(lines)}")
            break
        exs = [json.loads(x) for x in lines[k:k + batch]]
        outs = llm.chat([e["messages"][:1] for e in exs], greedy())
        write_jsonl(out, [{"i": k + j, "base": o.outputs[0].text} for j, o in enumerate(outs)], mode="a")
        print(f"pool: {k + len(exs)}/{len(lines)} after {(time.time() - t_start) / 3600:.2f} h", flush=True)


def phase_qe():
    _, data = setup_paths()
    import re

    from comet import download_model, load_from_checkpoint

    def strip(t):
        t = re.sub(r"^\s*\[TL note:.*$", "", t or "", flags=re.MULTILINE)
        return re.sub(r"\s*⟦\d+⟧\s*", " ", t).strip()

    def src_of(user):
        return strip(user.split("【待翻译文本】")[-1])

    kiwi_ckpt = [p for p in Path("/kaggle/input").glob("**/checkpoints/model.ckpt") if (p.parent.parent / "hparams.yaml").exists()]
    kiwi = load_from_checkpoint(str(kiwi_ckpt[0]))
    res = {}
    # teacher on the test sets: ref-based COMET + Kiwi
    tpath = WORK / "teacher_outputs.jsonl"
    if tpath.exists():
        rows = [json.loads(x) for x in tpath.read_text(encoding="utf-8").rstrip("\n").split("\n")]
        rows = [r for r in rows if r["set"] != "spans"]
        comet = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
        for name, model, with_ref in (("comet_ref", comet, True), ("comet_qe", kiwi, False)):
            data_ = [{"src": strip(r["source"]), "mt": strip(r["teacher"]),
                      **({"ref": strip(r["reference"])} if with_ref else {})} for r in rows]
            sc = model.predict(data_, batch_size=16, gpus=1, progress_bar=False).scores
            agg: dict = {}
            for r, s in zip(rows, sc):
                agg.setdefault(r["set"], []).append(s)
            res[f"{name}/teacher"] = {k: round(sum(v) / len(v), 4) for k, v in agg.items()}
        del comet
        (WORK / "teacher_comet.json").write_text(json.dumps(res, indent=2))
    # pool: Kiwi of the corpus target and of the base output, per segment
    bpath = WORK / "pool_base.jsonl"
    if bpath.exists():
        base = {r["i"]: r["base"] for r in map(json.loads, bpath.read_text(encoding="utf-8").rstrip("\n").split("\n"))}
        lines = (data / "examples" / "pool.jsonl").read_text(encoding="utf-8").rstrip("\n").split("\n")
        idx = sorted(base)
        exs = [json.loads(lines[i]) for i in idx]
        srcs = [src_of(e["messages"][0]["content"]) for e in exs]
        tgt = kiwi.predict([{"src": s, "mt": strip(e["messages"][1]["content"])} for s, e in zip(srcs, exs)],
                           batch_size=32, gpus=1, progress_bar=False).scores
        bas = kiwi.predict([{"src": s, "mt": strip(base[i])} for s, i in zip(srcs, idx)],
                           batch_size=32, gpus=1, progress_bar=False).scores
        write_jsonl(WORK / "pool_qe.jsonl", [{"i": i, "kiwi_target": round(a, 4), "kiwi_base": round(b, 4),
                                             "novel": e["meta"]["novel"], "source": e["meta"]["source"],
                                             "idiom": e["meta"]["idiom"]}
                                            for i, a, b, e in zip(idx, tgt, bas, exs)])


PHASES = {"teacher": phase_teacher, "merge": phase_merge, "consistency": phase_consistency,
          "pool": phase_pool, "qe": phase_qe}


# ------------------------------------------------------------------ orchestrator


def main():
    T_START_FILE.write_text(str(time.time()))
    sys.path.insert(0, str(find("**/src/kaggle_env.py").parent))
    from kaggle_env import pip_install
    # install before anything imports torch (vllm swaps torch on disk)
    pip_install(f"vllm=={VLLM}", "peft==0.22.0", "jieba==0.42.1", "pypinyin==0.55.0")
    try:
        pip_install("nvidia-cutlass-dsl")
    except Exception as e:
        print("cutlass:", e)
    status = {}
    env = {**os.environ, "USE_TF": "0", "TRANSFORMERS_NO_TF": "1", "TOKENIZERS_PARALLELISM": "false"}
    for name in ("teacher", "merge", "consistency", "pool", "qe"):
        if name == "qe":
            try:
                pip_install("unbabel-comet==2.2.7", "setuptools<81")
            except Exception as e:
                status["qe_install"] = repr(e)
        t0 = time.time()
        r = subprocess.run([sys.executable, __file__, name], env=env, capture_output=True, text=True, check=False)
        status[name] = {"rc": r.returncode, "s": round(time.time() - t0, 1),
                        "tail": (r.stdout[-800:] + "\n---\n" + r.stderr[-2500:]) if r.returncode else r.stdout[-400:]}
        (WORK / "status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False))
        print(name, status[name]["rc"], status[name]["s"], flush=True)
    import shutil
    shutil.rmtree(WORK / "merged", ignore_errors=True)       # already saved by zhen-eval; keep output small


if __name__ == "__main__":
    if len(sys.argv) > 1:
        PHASES[sys.argv[1]]()
    else:
        main()
