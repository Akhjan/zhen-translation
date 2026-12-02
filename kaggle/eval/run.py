"""Evaluation on Kaggle: base student vs fine-tuned student (vs Gemini reference).

Inputs: zhen-src (src/, eval/, configs/), zhen-data (examples/test*.jsonl, eval/hard_spans.jsonl, bibles/),
and the training kernel's output (lora_final/) via kernel_sources.

Steps
 1. merge LoRA into the base weights (peft, CPU)        -> /kaggle/working/merged  (also used for GGUF)
 2. generate with vLLM, greedy, for base and merged     -> outputs.jsonl
    sets: test (held-out chapters), test_novel (unseen novel), spans (hard-span checklist paragraphs)
 3. hard-span checklist + marker/length stats           -> results.json
 4. COMET (separate process): ref-based vs Gemini; reference-free QE if HF_TOKEN has CometKiwi access
Everything runs inside main(): vLLM spawns workers that re-import this file.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
VLLM = "0.33.0"


def find(pattern: str) -> Path:
    return next(Path("/kaggle/input").glob(pattern))


def main():
    t_start = time.time()
    code = find("**/src/kaggle_env.py").parent.parent
    sys.path.insert(0, str(code / "src"))
    sys.path.insert(0, str(code / "eval"))
    from eval_rows import build_eval_rows, structural_stats

    from config import load_config
    from kaggle_env import gpu_report, hf_token, pip_install

    # install everything BEFORE anything imports torch: vllm replaces torch on disk, and a torch that is
    # already imported then loads mismatched submodules (TypeError in torch._dynamo.config)
    pip_install(f"vllm=={VLLM}", "peft==0.22.0")
    cutlass_err = None
    try:
        pip_install("nvidia-cutlass-dsl")
    except Exception as e:
        cutlass_err = repr(e)

    cfg = load_config(code / "configs" / "phase1.yaml")
    S, G = cfg["student"], cfg["generation"]
    data = find("**/examples/test.jsonl").parent.parent
    res: dict = {"student": S["id"], "env": gpu_report()}
    if cutlass_err:
        res["cutlass_install"] = cutlass_err

    def save():
        (WORK / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))

    # ---------------- prompts
    rows, spans = build_eval_rows(data)
    res["n_prompts"] = {s: sum(r["set"] == s for r in rows) for s in ("test", "test_novel", "spans")}

    # ---------------- 1. merge LoRA
    lora = next(Path("/kaggle/input").glob("**/lora_final/adapter_config.json")).parent
    t0 = time.time()
    subprocess.check_call([sys.executable, "-c", f"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("{S['id']}", torch_dtype=torch.float16, device_map="cpu")
m = PeftModel.from_pretrained(base, "{lora}").merge_and_unload()
m.save_pretrained("{WORK / 'merged'}", safe_serialization=True)
AutoTokenizer.from_pretrained("{S['id']}").save_pretrained("{WORK / 'merged'}")
"""])
    res["merge_s"] = round(time.time() - t0, 1)
    save()

    # ---------------- 2. generate
    import torch
    from vllm import LLM, SamplingParams

    sp = SamplingParams(temperature=0.0, max_tokens=1024, repetition_penalty=G["repetition_penalty"])
    for name, path in (("base", S["id"]), ("finetuned", str(WORK / "merged"))):
        t0 = time.time()
        llm = LLM(model=path, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.85,
                  tensor_parallel_size=1, enable_prefix_caching=True)
        outs = llm.chat([r["messages"] for r in rows], sp)
        for r, o in zip(rows, outs):
            r[name] = o.outputs[0].text
        res[f"gen_{name}_s"] = round(time.time() - t0, 1)
        res[f"gen_{name}_tokens"] = sum(len(o.outputs[0].token_ids) for o in outs)
        del llm
        torch.cuda.empty_cache()
        save()
    with open(WORK / "outputs.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "messages"}, ensure_ascii=False) + "\n")

    # ---------------- 3. checklist + structural stats
    res.update(structural_stats(rows, spans, ["base", "finetuned"]))
    save()

    # ---------------- 4. COMET in its own process
    pip_install("unbabel-comet==2.2.7", "setuptools<81")   # torchmetrics needs pkg_resources
    # CometKiwi is gated: use the private zhen-cometkiwi dataset copy (Kaggle secrets are unreliable here)
    kiwi = [p for p in Path("/kaggle/input").glob("**/checkpoints/model.ckpt") if (p.parent.parent / "hparams.yaml").exists()]
    qe = ["--qe", "--kiwi", str(kiwi[0])] if kiwi else (["--qe"] if hf_token() else [])
    res["comet_qe_source"] = str(kiwi[0]) if kiwi else ("hf_token" if hf_token() else None)
    cmd = [sys.executable, str(code / "eval" / "comet_score.py"), str(WORK / "outputs.jsonl"),
           str(WORK / "comet.json"), *qe, "--systems", "base", "finetuned"]
    env = {**__import__("os").environ, "USE_TF": "0", "TRANSFORMERS_NO_TF": "1",  # TF import breaks on protobuf
           **({"HF_TOKEN": hf_token()} if hf_token() else {})}
    r = subprocess.run(cmd, check=False, env=env, capture_output=True, text=True)
    if r.returncode == 0:
        res["comet"] = json.loads((WORK / "comet.json").read_text())
    else:
        res["comet_error"] = r.stderr[-2000:]
    res["total_s"] = round(time.time() - t_start, 1)
    save()
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("/fails")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
