"""Student LoRA training on Kaggle (T4, fp16, Unsloth), completion-only loss, resumable.

Inputs (private datasets): zhen-src (src/ + configs/), zhen-data (examples/*.jsonl).
Outputs in /kaggle/working:
    checkpoints/checkpoint-N/   every train.save_steps (latest 2 kept) -> resume on rerun
    lora_final/                 adapter + tokenizer
    metrics.json                train/eval loss history, timings, versions
    samples.json                n_samples test chunks translated before and after training

Resume: if a previous run's output is attached as input (kernel_sources) or checkpoints already exist in
/kaggle/working, training continues from the latest checkpoint.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")       # Unsloth trains on one GPU; avoid DataParallel
WORK = Path("/kaggle/working")
CKPT = WORK / "checkpoints"


def find(pattern: str) -> Path:
    return next(Path("/kaggle/input").glob(pattern))


def latest_checkpoint() -> str | None:
    """Latest checkpoint in this session, else copy one from an attached previous run."""
    def newest(paths):
        paths = [p for p in paths if (p / "trainer_state.json").exists()]
        return max(paths, key=lambda p: int(p.name.split("-")[-1])) if paths else None

    here = newest(CKPT.glob("checkpoint-*"))
    if here:
        return str(here)
    prev = newest(Path("/kaggle/input").glob("**/checkpoints/checkpoint-*"))
    if prev:
        CKPT.mkdir(parents=True, exist_ok=True)
        dst = CKPT / prev.name
        shutil.copytree(prev, dst, dirs_exist_ok=True)
        return str(dst)
    return None


def main():
    t_start = time.time()
    sys.path.insert(0, str(find("**/src/kaggle_env.py").parent))
    from kaggle_env import gpu_report, hf_token, pip_install

    pip_install("unsloth==2026.11.13", "unsloth_zoo==2026.11.13")
    import torch
    from transformers import Trainer, TrainingArguments
    from unsloth import FastLanguageModel  # must precede transformers

    from config import load_config
    from prompt import parse_output, render_chat

    cfg = load_config(find("**/configs/phase1.yaml"))
    S, T = cfg["student"], cfg["train"]
    data_dir = find("**/examples/train.jsonl").parent
    train_ex = [json.loads(line) for line in (data_dir / "train.jsonl").read_text(encoding="utf-8").rstrip("\n").split("\n")]
    test_ex = [json.loads(line) for line in (data_dir / "test.jsonl").read_text(encoding="utf-8").rstrip("\n").split("\n")]
    metrics: dict = {"env": gpu_report(), "n_train": len(train_ex), "student": S["id"], "train_cfg": T}

    def save_json(name, obj):
        (WORK / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False))

    model, tok = FastLanguageModel.from_pretrained(S["id"], max_seq_length=S["max_seq_len"], dtype=torch.float16,
                                                   load_in_4bit=False, token=hf_token())
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    # ---------------- encode: loss only on the assistant turn, up to and including EOS
    def encode(ex):
        full = tok(render_chat(tok, ex["messages"]), add_special_tokens=False)["input_ids"]
        pre = tok(render_chat(tok, ex["messages"][:1]), add_special_tokens=False)["input_ids"]
        assert full[:len(pre)] == pre, "prompt is not a token prefix"
        labels = [-100] * len(pre) + full[len(pre):]
        if eos_id in full[len(pre):]:                       # mask template tokens after EOS
            k = len(pre) + full[len(pre):].index(eos_id) + 1
            labels[k:] = [-100] * (len(full) - k)
        return {"input_ids": full[:S["max_seq_len"]], "labels": labels[:S["max_seq_len"]]}

    train_ds = [encode(e) for e in train_ex]
    eval_ds = [encode(e) for e in test_ex[:T["n_eval_loss"]]]

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            lab[i, :k] = torch.tensor(b["labels"])
            att[i, :k] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    # ---------------- sample translations (batched, greedy)
    samples = test_ex[:T["n_samples"]]

    def translate(tag):
        FastLanguageModel.for_inference(model)
        tok.padding_side = "left"
        outs = []
        t0 = time.time()
        for k in range(0, len(samples), 6):
            batch = samples[k:k + 6]
            prompts = [render_chat(tok, e["messages"][:1]) for e in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=1024, do_sample=False, eos_token_id=eos_id,
                                     pad_token_id=pad_id, repetition_penalty=1.05)
            for e, g in zip(batch, gen):
                text = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                n = len(e["messages"][1]["content"].split("⟦")) - 1
                outs.append({"tag": tag, "text": text, "markers_ok": parse_output(text, n).complete})
        tok.padding_side = "right"
        metrics[f"gen_{tag}_s"] = round(time.time() - t0, 1)
        return outs

    resume = latest_checkpoint()
    before = translate("base") if resume is None else []
    metrics["resumed_from"] = resume

    model = FastLanguageModel.get_peft_model(
        model, r=T["lora_r"], lora_alpha=T["lora_alpha"], lora_dropout=T["lora_dropout"], bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=0)
    FastLanguageModel.for_training(model)

    args = TrainingArguments(
        output_dir=str(CKPT), num_train_epochs=T["epochs"], per_device_train_batch_size=T["per_device_batch"],
        gradient_accumulation_steps=T["grad_accum"], learning_rate=T["lr"], warmup_steps=T["warmup_steps"],
        lr_scheduler_type="cosine", max_grad_norm=T["max_grad_norm"], weight_decay=0.0,
        fp16=True, bf16=False, optim="adamw_torch", logging_steps=2,
        save_strategy="steps", save_steps=T["save_steps"], save_total_limit=2,
        eval_strategy="steps", eval_steps=T["eval_steps"], per_device_eval_batch_size=2,
        report_to=[], seed=0, dataloader_num_workers=0, remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, data_collator=collate)
    if resume is None:                                     # baseline: base model + fresh (zero) LoRA
        metrics["eval_before"] = trainer.evaluate()
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume)
    metrics["train_s"] = round(time.time() - t0, 1)
    metrics["log_history"] = trainer.state.log_history
    metrics["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    save_json("metrics.json", metrics)

    model.save_pretrained(str(WORK / "lora_final"))
    tok.save_pretrained(str(WORK / "lora_final"))

    after = translate("finetuned")
    rows = []
    for k, e in enumerate(samples):
        rows.append({"meta": e["meta"], "source": e["messages"][0]["content"].split("【待翻译文本】")[-1].strip(),
                     "reference": e["messages"][1]["content"],
                     "base": before[k]["text"] if before else None, "finetuned": after[k]["text"],
                     "markers_ok": {"base": before[k]["markers_ok"] if before else None,
                                    "finetuned": after[k]["markers_ok"]}})
    save_json("samples.json", rows)
    metrics["total_s"] = round(time.time() - t_start, 1)
    import transformers

    metrics["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__}
    save_json("metrics.json", metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k != "log_history"}, indent=2))


if __name__ == "__main__":
    main()
