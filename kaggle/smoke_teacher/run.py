"""Smoke test (~0.3 GPU-h): does vLLM serve the teacher on 2x T4 (fp16, TP=2)?

Writes /kaggle/working/smoke_teacher.json with versions, load time, outputs and throughput.

Everything runs inside main(): vLLM starts its tensor-parallel workers with the "spawn" method,
which re-imports this file, so nothing may run at import time.
"""
import json
import sys
import time
import traceback
from pathlib import Path

VLLM = "0.33.0"
PROMPT = "将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n{src}"
SRC = [
    "他嘴上没毛，办事不牢。",
    "毕业包分配，直升机干部一个接一个地往下派。",
    "王姐一大早就到了大院，倍儿早。",
] * 8


def main():
    # bootstrap: locate the attached private code dataset (mount layout varies) and import src/
    sys.path.insert(0, str(next(Path("/kaggle/input").glob("**/src/kaggle_env.py")).parent))
    from kaggle_env import WORKING, add_code_to_path, gpu_report, pip_install

    add_code_to_path()
    from config import load_config

    cfg = load_config(next(WORKING.parent.glob("input/**/configs/phase1.yaml")))
    T, G = cfg["teacher"], cfg["generation"]
    out: dict = {"teacher": T["id"]}

    def save():
        (WORKING / "smoke_teacher.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    try:
        # vLLM 0.34's kernel warm-up imports `cutlass` (MiniMax-M3 code) without depending on it -> use 0.33.
        pip_install(f"vllm=={VLLM}")
        try:                                   # belt and braces; never fatal
            pip_install("nvidia-cutlass-dsl")
        except Exception as e:
            out["cutlass_install"] = repr(e)
        import vllm
        from vllm import LLM, SamplingParams

        out["vllm"] = vllm.__version__
        out["env"] = gpu_report()
        t0 = time.time()
        llm = LLM(model=T["id"], tensor_parallel_size=T["tensor_parallel_size"], dtype=T["dtype"],
                  max_model_len=T["max_model_len"], gpu_memory_utilization=T["gpu_memory_utilization"],
                  enable_prefix_caching=True)
        out["load_s"] = round(time.time() - t0, 1)
        sp = SamplingParams(temperature=G["temperature"], top_p=G["top_p"], top_k=G["top_k"],
                            repetition_penalty=G["repetition_penalty"], max_tokens=256)
        msgs = [[{"role": "user", "content": PROMPT.format(src=s)}] for s in SRC]
        t0 = time.time()
        res = llm.chat(msgs, sp)
        dt = time.time() - t0
        ntok = sum(len(r.outputs[0].token_ids) for r in res)
        out["batch_gen_tok_per_s"] = round(ntok / dt, 1)
        out["samples"] = [{"src": s, "out": r.outputs[0].text} for s, r in zip(SRC[:3], res[:3])]
        out["ok"] = True
    except Exception:
        out["ok"] = False
        out["error"] = traceback.format_exc()[-4000:]
    save()
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
