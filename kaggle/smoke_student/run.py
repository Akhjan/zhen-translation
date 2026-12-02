"""Smoke test (~0.3 GPU-h): can we LoRA-train the student on a T4 in fp16?

Tries Unsloth first, falls back to plain transformers+PEFT. Writes /kaggle/working/smoke_student.json.
"""
import json
import sys
import time
import traceback
from pathlib import Path

# bootstrap: locate the attached private code dataset (mount layout varies) and import src/
sys.path.insert(0, str(next(Path("/kaggle/input").glob("**/src/kaggle_env.py")).parent))
from kaggle_env import WORKING, add_code_to_path, hf_token, pip_install

add_code_to_path()
from config import load_config

cfg = load_config(next(WORKING.parent.glob("input/**/configs/phase1.yaml")))
STUDENT = cfg["student"]["id"]
out: dict = {"student": STUDENT, "steps": {}}


def save():
    (WORKING / "smoke_student.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


EXAMPLES = [
    ("他嘴上没毛，办事不牢。", "He's still wet behind the ears; you can't count on him."),
    ("王姐，我先走了。", "Sister Wang, I'll head off first."),
    ("毕业包分配，不用愁工作。", "Graduates get a job assignment, so there's no need to worry about work."),
    ("小胥倍儿早就到了。", "Little Xu got there super early."),
]
PROMPT = "将以下文本翻译为English，注意只需要输出翻译后的结果，不要额外解释：\n\n{src}"


def try_unsloth():
    pip_install("unsloth==2026.11.13", "unsloth_zoo==2026.11.13")
    import torch
    from unsloth import FastLanguageModel  # must precede transformers import

    model, tok = FastLanguageModel.from_pretrained(
        STUDENT, max_seq_length=2048, dtype=torch.float16, load_in_4bit=False, token=hf_token()
    )
    model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth")
    return model, tok


def try_peft():
    pip_install("peft==0.22.0")
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(STUDENT, token=hf_token())
    model = AutoModelForCausalLM.from_pretrained(STUDENT, torch_dtype=torch.float16, attn_implementation="sdpa",
                                                 device_map={"": 0}, token=hf_token())
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    return model, tok


def train_steps(model, tok, n=4):
    """Tiny completion-only fp16 loop with AMP + GradScaler (no bf16 on T4)."""
    import torch

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    scaler = torch.amp.GradScaler("cuda")
    losses = []
    model.train()
    for i in range(n):
        src, tgt = EXAMPLES[i % len(EXAMPLES)]
        msgs = [{"role": "user", "content": PROMPT.format(src=src)}]
        prompt_ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        if hasattr(prompt_ids, "input_ids"):
            prompt_ids = prompt_ids["input_ids"]
        tgt_ids = tok(tgt + (tok.eos_token or ""), add_special_tokens=False)["input_ids"]
        ids = torch.tensor([prompt_ids + tgt_ids], device="cuda")
        labels = ids.clone()
        labels[0, : len(prompt_ids)] = -100  # completion-only
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=ids, labels=labels).loss
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad()
        losses.append(round(loss.item(), 4))
    return losses


def generate(model, tok, src):
    import torch

    model.eval()
    msgs = [{"role": "user", "content": PROMPT.format(src=src)}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    if hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    ids = ids.to("cuda")
    t = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        o = model.generate(ids, max_new_tokens=64, do_sample=False)
    new = o[0, ids.shape[1]:]
    return tok.decode(new, skip_special_tokens=True), round(len(new) / (time.time() - t), 1)


for name, loader in [("unsloth", try_unsloth), ("peft", try_peft)]:
    rec: dict = {}
    out["steps"][name] = rec
    try:
        t0 = time.time()
        model, tok = loader()
        rec["load_s"] = round(time.time() - t0, 1)
        rec["chat_template_sample"] = tok.apply_chat_template(
            [{"role": "user", "content": "你好"}], add_generation_prompt=True, tokenize=False)
        rec["gen_before"] = generate(model, tok, "他嘴上没毛，办事不牢。")
        rec["losses"] = train_steps(model, tok)
        rec["gen_after"] = generate(model, tok, "他嘴上没毛，办事不牢。")
        import torch

        rec["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        rec["ok"] = True
    except Exception:
        rec["ok"] = False
        rec["error"] = traceback.format_exc()[-4000:]
    save()
    if rec["ok"]:
        break  # first working path wins

try:
    from kaggle_env import gpu_report

    out["env"] = gpu_report()
    import transformers

    out["env"]["transformers"] = transformers.__version__
except Exception as e:
    out["env_error"] = repr(e)
save()
print(json.dumps(out, indent=2, ensure_ascii=False))
