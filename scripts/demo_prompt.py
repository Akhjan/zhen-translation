"""Render the full prompt for one chunk of a sample chapter, using the student's chat template.

    uv run python scripts/demo_prompt.py samples/ch1421.txt data/samples/ch1421.en.txt \
        configs/bibles/biology_guy.seed.json --find 嘴上没毛 --chunk 3
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import load_config
from prompt import Bible, Pair, build_messages, render_chat, tokenizer_counter

ap = argparse.ArgumentParser()
ap.add_argument("zh"), ap.add_argument("en"), ap.add_argument("bible")
ap.add_argument("--find", required=True), ap.add_argument("--chunk", type=int, default=3)
a = ap.parse_args()

# minimal alignment for the demo (the real cleanup lives in the loader, step 3)
zh = [ln.strip() for ln in re.split(r"\n+", Path(a.zh).read_text()) if ln.strip()][1:]
zh = [z for z in zh if z != "(本章完)"]
en = [p.strip() for p in re.split(r"\n\s*\n", Path(a.en).read_text()) if p.strip()]
while en and en[0].lower().startswith("chapter"):
    en.pop(0)
assert len(zh) == len(en) or abs(len(zh) - len(en)) == 1, (len(zh), len(en))

i = next(k for k, z in enumerate(zh) if a.find in z)
from transformers import AutoTokenizer

cfg = load_config()
tok = AutoTokenizer.from_pretrained(cfg["student"]["id"])
count = tokenizer_counter(tok)
bible = Bible.model_validate_json(Path(a.bible).read_text())
prev = [Pair(z, e) for z, e in zip(zh[:i], en[:i])]
msgs = build_messages(bible, zh[i:i + a.chunk], prev, window_pairs=cfg["prompt"]["window_pairs"],
                      window_tokens=cfg["prompt"]["window_token_cap"],
                      bible_tokens=cfg["prompt"]["bible_token_target"][1], count_tokens=count)
text = render_chat(tok, msgs)
print(text)
print("\n" + "-" * 60)
print(f"paragraph index {i} (0-based, title removed); chunk = {a.chunk} paragraphs")
print(f"prompt tokens (student tokenizer): {len(tok(text, add_special_tokens=False)['input_ids'])}")
print("Gemini reference for this chunk:")
for e in en[i:i + a.chunk]:
    print("  ", e)
