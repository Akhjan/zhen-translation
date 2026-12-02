"""Turn the aligned corpus into chat-format training/eval examples in the shared prompt template.

    uv run python src/build_examples.py --n-train 500            # phase-1 sample
    uv run python src/build_examples.py --n-train 0              # 0 = every train chunk

Reads data/corpus/*.jsonl (Gemini) and *.chatgpt.jsonl, plus data/bibles/<slug>.draft.json.
Writes data/examples/{train,test,test_novel}.jsonl: {"messages": [user, assistant], "meta": {...}}
and data/examples/stats.json.

Per chapter: person-name variants are rewritten to the bible spelling; consecutive good paragraphs
are cut into chunks of 3-8 (<= ~600 zh chars); each chunk gets up to 3 previous good pairs as window and
the bible entries relevant to it. Train examples get augmentation (bible-swap, entry dropout, some
without a bible) and are sampled with weights: novels flattened (count^0.5), ChatGPT pairs x0.5,
chunks containing an idiom x1.5. Eval examples are never augmented.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from augment import drop_entries, swap_names
from bible_builder import norm_key
from config import load_config
from novelflow_loader import OK, PASSTHROUGH, slugify
from prompt import Bible, Pair, approx_tokens, build_messages

GOOD = {OK, PASSTHROUGH}


# ---------------------------------------------------------------- name normalization


_DEMONYM = ("ian", "ish", "ese", "ans", "ans", "brits", "ic", "ern")


def same_name(a: str, b: str, min_ratio: float = 0.8) -> bool:
    """Spelling variants of one name: identical letters ignoring spaces/hyphens/case, the same words
    reordered (Hokuto Kubo / Kubo Hokuto), or a close typo (Lu Chencai / Lu Chengcai).
    Not: Annabelle / Anna, Zhang Jingjing / Zhang Liangliang, Bai Lao / Old Master Bai."""
    from difflib import SequenceMatcher

    ka, kb = norm_key(a), norm_key(b)
    if not ka or not kb:
        return False
    if ka == kb or sorted(a.lower().split()) == sorted(b.lower().split()):
        return True
    if any(w.lower().endswith(_DEMONYM) for w in (a, b)):
        return False                                    # Canadian/Canada, British/Brits are words, not names
    return len(a.split()) == len(b.split()) and SequenceMatcher(None, ka, kb).ratio() >= min_ratio \
        and abs(len(ka) - len(kb)) <= 2


def name_rewrites(bible: Bible) -> dict[str, str]:
    """variant -> canonical for bible names, only when the variant is clearly the same name spelled
    differently (see same_name). Terms and address forms are never rewritten."""
    return {v: e.en for e in bible.names for v in e.variants if same_name(v, e.en)}


def apply_rewrites(text: str, rewrites: dict[str, str]) -> str:
    for v in sorted(rewrites, key=len, reverse=True):        # longest first: 'Xu An Qing' before 'Xu An'
        if v in text:
            text = re.sub(rf"(?<![A-Za-z]){re.escape(v)}(?![A-Za-z])", rewrites[v], text)
    return text


# ---------------------------------------------------------------- idioms


def idiom_set() -> set[str]:
    import logging

    import jieba
    import jieba.posseg as pseg

    jieba.setLogLevel(logging.ERROR)
    jieba.initialize()
    return {w for w, t in pseg.dt.word_tag_tab.items() if t == "i" and len(w) == 4}


def has_idiom(text: str, idioms: set[str]) -> bool:
    return any(text[k:k + 4] in idioms for k in range(len(text) - 3))


# ---------------------------------------------------------------- chunking


def chunk_chapter(pairs: list[dict], rng: random.Random, min_par: int = 3, max_par: int = 8,
                  max_zh: int = 600, window: int = 3) -> list[tuple[list[Pair], list[Pair]]]:
    """[(window_pairs, chunk_pairs)]. Chunks never cross a gap in paragraph index or a non-good pair;
    the window only holds good pairs and resets at gaps."""
    out = []
    run: list[dict] = []
    runs: list[list[dict]] = []
    prev_i = None
    for p in pairs:
        contiguous = prev_i is None or p.get("i", prev_i + 1) == prev_i + 1
        if p["flag"] in GOOD and contiguous:
            run.append(p)
        else:
            if run:
                runs.append(run)
            run = [p] if p["flag"] in GOOD else []
        prev_i = p.get("i", (prev_i or 0) + 1)
    if run:
        runs.append(run)
    for run in runs:
        k = 0
        while k < len(run):
            size = rng.randint(min_par, max_par)
            chunk = []
            zh_len = 0
            for p in run[k:k + size]:
                if chunk and zh_len + len(p["zh"]) > max_zh:
                    break
                chunk.append(p)
                zh_len += len(p["zh"])
            if len(chunk) >= min(min_par, len(run) - k) and any(p["flag"] == OK for p in chunk):
                win = [Pair(p["zh"], p["en"]) for p in run[max(0, k - window):k]]
                out.append((win, [Pair(p["zh"], p["en"]) for p in chunk]))
            k += len(chunk)
    return out


# ---------------------------------------------------------------- main


def load_bibles(d: Path) -> dict[str, Bible]:
    out = {}
    for f in d.glob("*.draft.json"):
        b = Bible.model_validate_json(f.read_text(encoding="utf-8"))
        out[slugify(b.title_en)] = b
    return out


def make_example(bible: Bible | None, win: list[Pair], chunk: list[Pair], rng: random.Random | None,
                 meta: dict, aug: dict | None = None) -> dict:
    cur = [p.zh for p in chunk]
    tgt = [p.en for p in chunk]
    if rng is not None and aug and bible is not None:
        if rng.random() < aug["no_bible"]:
            bible = None
            meta["aug"] = "no_bible"
        else:
            if rng.random() < aug["swap"]:
                bible, tgt, win = swap_names(bible, cur, tgt, win, rng=rng, p=0.5)
                meta["aug"] = "swap"
            if rng.random() < aug["drop"]:
                bible = drop_entries(bible, rng, p=0.2)
                meta["aug"] = meta.get("aug", "") + "+drop"
    msgs = build_messages(bible, cur, win, target=tgt, allow_tl_notes=False)
    meta["tokens"] = approx_tokens(msgs[0]["content"]) + approx_tokens(msgs[1]["content"])
    return {"messages": msgs, "meta": meta}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    ap.add_argument("--bibles", type=Path, default=Path("data/bibles"))
    ap.add_argument("--out", type=Path, default=Path("data/examples"))
    ap.add_argument("--n-train", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=150, help="per test set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rebuild-test", action="store_true", help="regenerate the frozen test sets")
    ap.add_argument("--pool-only", action="store_true",
                    help="write every train chunk unaugmented to pool.jsonl (for QE filtering) and stop")
    a = ap.parse_args(argv)
    cfg = load_config()
    max_tokens = cfg["student"]["max_seq_len"]
    rng = random.Random(a.seed)
    bibles = load_bibles(a.bibles)
    idioms = idiom_set()

    pools: dict[str, list[tuple]] = defaultdict(list)       # split -> [(weight_key, bible_slug, win, chunk, meta)]
    rewrites_cache: dict[str, dict[str, str]] = {}
    stats: Counter = Counter()
    for f in sorted(a.corpus.glob("*.jsonl")):
        source = "chatgpt" if f.name.endswith(".chatgpt.jsonl") else "gemini"
        for line in f.open(encoding="utf-8"):
            ch = json.loads(line)
            if ch["split"] == "gap":
                continue
            slug = slugify(ch["novel"])
            bible = bibles.get(slug)
            if slug not in rewrites_cache:
                rewrites_cache[slug] = name_rewrites(bible) if bible else {}
            rw = rewrites_cache[slug]
            pairs = [{**p, "en": apply_rewrites(p["en"], rw)} if rw else p for p in ch["pairs"]]
            stats["names_rewritten"] += sum(1 for p, q in zip(ch["pairs"], pairs) if p["en"] != q["en"])
            for win, chunk in chunk_chapter(pairs, rng):
                meta = {"novel": ch["novel"], "chapter": ch["chapter"], "source": source, "split": ch["split"],
                        "idiom": has_idiom("".join(p.zh for p in chunk), idioms), "n_par": len(chunk)}
                pools[ch["split"]].append((slug, win, chunk, meta))
    for split, items in pools.items():
        stats[f"chunks_{split}"] = len(items)

    a.out.mkdir(parents=True, exist_ok=True)
    aug = {"swap": 0.35, "drop": 0.3, "no_bible": 0.1}

    # weighted train sampling
    train = pools.get("train", [])
    per_novel = Counter(m["novel"] for *_, m in train)
    weights = [(per_novel[m["novel"]] ** 0.5 / per_novel[m["novel"]]) * (0.5 if m["source"] == "chatgpt" else 1.0)
               * (1.5 if m["idiom"] else 1.0) for *_, m in train]
    n = len(train) if a.n_train == 0 else min(a.n_train, len(train))
    if a.n_train == 0:
        chosen = list(range(len(train)))
        rng.shuffle(chosen)
    else:                                                    # weighted sampling without replacement
        keys = [rng.random() ** (1.0 / w) for w in weights]
        chosen = sorted(range(len(train)), key=lambda i: -keys[i])[:n]

    def write(name: str, items: list[tuple], augment: bool):
        kept = 0
        with open(a.out / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for slug, win, chunk, meta in items:
                ex = make_example(bibles.get(slug), win, chunk, rng if augment else None, dict(meta),
                                  aug if augment else None)
                if ex["meta"]["tokens"] > max_tokens:
                    stats[f"{name}_too_long"] += 1
                    continue
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
                kept += 1
                for k in ("novel", "source", "aug"):
                    if ex["meta"].get(k):
                        stats[f"{name}.{k}={ex['meta'][k]}"] += 1
                stats[f"{name}_idiom"] += ex["meta"]["idiom"]
        stats[f"{name}_written"] = kept

    if a.pool_only:
        write("pool", train, augment=False)
        print(json.dumps({k: v for k, v in stats.items() if k.startswith(("pool", "chunks"))}, indent=2))
        return
    write("train", [train[i] for i in chosen], augment=True)
    # test sets are frozen once written, so scores stay comparable across training runs
    test_rng = random.Random(a.seed + 1)                     # independent of train sampling
    for split in ("test", "test_novel"):
        if (a.out / f"{split}.jsonl").exists() and not a.rebuild_test:
            stats[f"{split}_kept_frozen"] = sum(1 for _ in (a.out / f"{split}.jsonl").open(encoding="utf-8"))
            continue
        items = pools.get(split, [])
        test_rng.shuffle(items)
        write(split, items[:a.n_test], augment=False)
    (a.out / "stats.json").write_text(json.dumps(dict(sorted(stats.items())), indent=2, ensure_ascii=False))
    print(json.dumps(dict(sorted(stats.items())), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
