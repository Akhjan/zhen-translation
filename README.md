# zh→en web-novel translator (on-device)

A small model (student: `tencent/Hy-MT3-1.8B`, Apache-2.0) fine-tuned to translate long web novels
consistently. Context comes from a compact **series bible** plus a short **sliding window** of the
previous source/translation pairs. The teacher (`tencent/Hy-MT3-7B`, Apache-2.0) generates the
training data on Kaggle with vLLM. Model IDs and settings live in [configs/phase1.yaml](configs/phase1.yaml).

## Layout
```
src/        all logic (prompt, bible, chunker, teacher, eval helpers); Kaggle kernels import it
kaggle/     one folder per kernel: kernel-metadata.json (always private, T4x2) + thin run.py
configs/    phase1.yaml: models, generation params, Kaggle settings
eval/       hard-span checklist + scorers
samples/    raw chapters (gitignored)
data/       generated JSONL, checkpoints pulled from Kaggle (gitignored)
scripts/    push_code.sh (code -> private dataset), check_private.py
tests/      pytest
```

## Setup (Mac)
```bash
brew install uv
uv sync --all-extras
uv tool install --python 3.12 --with six kaggle   # Kaggle CLI; token in ~/.kaggle/
uv tool update-shell                              # puts ~/.local/bin on PATH
uv run pytest
```

## Kaggle workflow
Code reaches Kaggle as a **private dataset** `<user>/zhen-src` (src/ + configs/, never novel text).
Each kernel attaches it and calls into `src/`.

```bash
./scripts/push_code.sh "msg"                 # create/version the private code dataset
uv run python scripts/check_private.py       # guard: every kernel must be is_private
kaggle kernels push -p kaggle/<kernel>       # e.g. smoke_student
kaggle kernels status akhjanyerkin/zhen-<kernel>
kaggle kernels logs   akhjanyerkin/zhen-<kernel>
kaggle kernels output akhjanyerkin/zhen-<kernel> -p data/kaggle/<kernel>
```

Rules: everything **private**; fp16 + SDPA (T4 has no bf16 or FlashAttention 2); jobs write
checkpoints to `/kaggle/working` often and resume from the latest; the 12 h session limit and
~20 GB working-dir limit apply.

**Secrets:** the Hy-MT models are public, so an HF token is optional. If you need one (rate limits,
gated fallback), open the kernel in the Kaggle editor → *Add-ons → Secrets* → add `HF_TOKEN` and
enable it for that kernel. `src/kaggle_env.hf_token()` reads it.

## Phase 1 steps
1. Scaffold + smoke kernels (student LoRA on T4, teacher on vLLM TP=2) ← current
2. `src/prompt.py` – bible schema, renderer, relevant-entry selector, prompt builder
3. `src/bible_builder.py` – draft bible from chapters
4. `src/chunker.py` – paragraphs → (window, current) items
5. `kaggle/teacher_gen` – resumable vLLM generation + filters (~500 items)
6. BWB corpus loader (after license check)
7. `kaggle/train_student` – LoRA, fp16, completion-only, resumable
8. `eval/` – COMET + hard-span checklist (+ optional LLM judge)
9. GGUF export (Q4_K_M) + llama.cpp on Mac

## Licenses
Student and teacher are Apache-2.0 (Hy-MT3). HY-MT1.5 was dropped: its Tencent HY Community License
excludes the EU, UK and South Korea, and §5(b) bars using its outputs to improve non-HY models.
