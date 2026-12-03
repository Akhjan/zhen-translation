"""Draft a series bible for a NEW novel from the Chinese text alone (no existing translation needed).

    uv run python src/bible_zh.py data/raw/novels/my_novel/ --title "My Novel" --out data/bibles
    uv run python src/bible_zh.py data/corpus/rebirth_of_the_wild_era.jsonl --out data/bibles_zh   # zh side only

Input: a folder of chapter .txt files (sorted by name), one .txt, or a corpus .jsonl (only `zh` is read).

1. Candidates (Chinese only, same rules as bible_builder): jieba proper nouns, surname n-grams, forms of
   address (王姐, 小胥), and terms far more frequent here than in general Chinese.
2. Renderings: the local model translates each candidate in up to 3 example contexts from the novel.
   Agreement across contexts -> high confidence. Names whose rendering matches their pinyin get the
   canonical pinyin spelling (Song Weiyang); others keep the model's (深城 -> Shenzhen, 安娜 -> Anna).
   A "name" the model renders in lowercase is not a name (张开 -> open) and is dropped.
3. Writes <slug>.draft.json + <slug>.review.md (sorted by frequency, disagreements first).
   Re-running keeps every entry already in the existing draft (your edits win) and only adds new ones.
   The model's raw answers are cached in <slug>.renderings.json, so re-runs only query new candidates.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bible_builder import SURNAMES, Candidate, collect_candidates, merge_seed, norm_key, pinyin_forms
from prompt import Bible, Entry, Style

CONTEXT_PROMPT = "{ctx}\n参考上面的信息，把下面的文本翻译成English，注意不需要翻译上文，也不要额外解释：\n{term}"
_SENT = re.compile(r"[^。！？!?…]*[。！？!?…]+[”’\"」]?|[^。！？!?…]+$")
_CAP_NAME = re.compile(r"^(?:[A-Z][a-zA-Z'\-]*\.?)(?:\s+(?:[A-Z][a-zA-Z'\-]*\.?|of|the|de|van|von))*$")


# ---------------------------------------------------------------- input


def read_paragraphs(src: Path) -> list[str]:
    files = sorted(src.glob("*.txt")) if src.is_dir() else [src]
    out: list[str] = []
    for f in files:
        if f.suffix == ".jsonl":
            for line in f.read_text(encoding="utf-8").rstrip("\n").split("\n"):
                ch = json.loads(line)
                out += [p["zh"] for p in ch.get("pairs", []) if p.get("zh")]
        else:
            out += [ln.strip() for ln in f.read_text(encoding="utf-8").split("\n") if ln.strip()]
    return out


# ---------------------------------------------------------------- contexts + model renderings


def contexts(zh: str, paragraphs: list[str], ids: list[int], k: int = 3, width: int = 60) -> list[str]:
    """Up to k short, varied snippets (the sentence holding the term, trimmed to ~width chars each side)."""
    picks = ids if len(ids) <= k else [ids[round(i * (len(ids) - 1) / (k - 1))] for i in range(k)]
    out = []
    for i in picks:
        p = paragraphs[i]
        sents = [s for s in _SENT.findall(p) if zh in s] or [p]
        s = sents[0]
        j = s.find(zh)
        s = s[max(0, j - width): j + len(zh) + width]
        if s not in out:
            out.append(s)
    return out


def clean_rendering(text: str) -> str:
    t = text.strip().split("\n")[0].strip()
    return re.sub(r"^[\"'“‘(\[]+|[\"'”’)\].,;:!?。，]+$", "", t).strip()


_ARTICLE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)
_SMALL = {"of", "the", "and", "for", "in", "on", "de", "van", "von", "to", "a"}
_COMMON: set[str] | None = None


def common_words() -> set[str]:
    """Lowercase English words that are ordinary mid-sentence words (configs/common_en.txt)."""
    global _COMMON
    if _COMMON is None:
        f = Path(__file__).resolve().parent.parent / "configs" / "common_en.txt"
        _COMMON = {w for w in f.read_text(encoding="utf-8").split("\n") if w and not w.startswith("#")} \
            if f.exists() else set()
    return _COMMON


def normalize(c: Candidate, o: str) -> str:
    o = clean_rendering(o)
    if c.kind == "term":
        o = _ARTICLE.sub("", o)
        words = o.split()
        proper = all(w[0].isupper() for w in words if w.lower() not in _SMALL) and \
            (len(words) > 1 or words[0].lower() not in common_words())     # 'Wujiaochang' stays capitalized
        if words and not proper:
            o = o[0].lower() + o[1:]                  # 'Shareholding system' -> 'shareholding system'
    return o


def collapse(outs: list[str], max_words: int) -> list[str]:
    """An answer that contains a shorter answer (the model went on to translate the context:
    'Lu Huizhen finally smiled') counts as that shorter answer; leftover long sentences are dropped."""
    res = []
    for o in outs:
        inner = [q for q in outs if q and q != o and len(q) < len(o)
                 and re.search(rf"(?<![A-Za-z]){re.escape(q)}(?![A-Za-z])", o, re.IGNORECASE)]
        if inner:
            o = min(inner, key=len)
        if o and len(o.split()) <= max_words:
            res.append(o)
    return res


def is_person(c: Candidate) -> bool:
    """A Chinese personal name: 2-3 chars, tagged as a person by jieba or found by the surname rule
    (not 小X/老X/阿X, which are forms of address)."""
    if c.kind != "name" or len(c.zh) not in (2, 3) or c.zh[0] in "小老阿":
        return False
    return c.pos in ("nr", "nrfg", "nrt") or (c.pos == "surname_ngram" and c.zh[0] in SURNAMES)


_TRAIL = set("的了着过地得们")                   # 方的, 白了: a word glued to a particle
_LEAD = set("和与跟把被从向给让")                  # 和陈: a conjunction/preposition glued to a name


def fragments(cands: list[Candidate], paragraphs: list[str], dominance: float = 0.7) -> set[str]:
    """Candidates that are pieces of something longer or glued to a particle:
    almost always followed (金牛资 -> 本, 段时 -> 间) or preceded (牛资本 <- 金) by the same character,
    ending in a particle (陈桃的), starting with a conjunction (和陈), or another candidate plus one
    leading character (于中国 = 于 + 中国)."""
    out = set()
    by_zh = {c.zh: c for c in cands}
    for c in cands:
        z = c.zh
        if z[-1] in _TRAIL or (z[0] in _LEAD and len(z) <= 3):
            out.add(z)
            continue
        if c.kind == "address":                        # regex-built forms (宋老板, 助理小吴): not fragments
            continue
        rest = by_zh.get(z[1:])
        if c.pos == "surname_ngram" and len(z) >= 3 and rest is not None and rest.count >= c.count:
            out.add(z)
            continue
        right: Counter[str] = Counter()
        left: Counter[str] = Counter()
        n = 0
        for i in c.pair_ids:
            p = paragraphs[i]
            for m in re.finditer(re.escape(z), p):
                n += 1
                if m.end() < len(p):
                    right[p[m.end()]] += 1
                if m.start() > 0:
                    left[p[m.start() - 1]] += 1
        if n >= 5:
            for side in (right, left):
                ch, k = side.most_common(1)[0] if side else ("", 0)
                if k >= dominance * n and re.match(r"[㐀-鿿]", ch or " "):
                    out.add(z)
                    break
    return out


def pinyin_like(en: str, py_display: str) -> bool:
    """'Fan Ximian' for 樊馨曼 (Fan Xinman): same surname word and word count -> a mis-heard pinyin name."""
    a, b = en.split(), py_display.split()
    return len(a) == len(b) and a[0].lower() == b[0].lower()


@dataclass
class Drafted:
    cand: Candidate
    en: str
    outputs: list[str]
    contexts: list[str]
    confidence: str                      # high | low | rejected
    reason: str = ""
    variants: list[str] = field(default_factory=list)


def decide(c: Candidate, raw: list[str]) -> tuple[str, str, str, list[str]]:
    """(en, confidence, reason, variants) from the model's renderings in context."""
    outs = collapse([normalize(c, o) for o in raw], 4 if c.kind != "term" else 6)
    if not outs:
        return "", "rejected", "no usable answer", []
    groups = Counter(norm_key(o) for o in outs)
    top_key, top_n = groups.most_common(1)[0]
    en = Counter(o for o in outs if norm_key(o) == top_key).most_common(1)[0][0]
    variants = sorted({o for o in outs if norm_key(o) != top_key})
    agree = top_n / len(raw)
    if c.kind in ("name", "address"):
        if " " not in en and en.lower() in common_words():
            return en, "rejected", "an ordinary English word, not a name", variants
        if not _CAP_NAME.match(en):
            return en, "rejected", "rendered as an ordinary word, not a name", variants
        if is_person(c) and (py := pinyin_forms(c.zh)):
            if norm_key(en) == py[0] and len(en.split()) < len(py[1].split()):
                pass                                    # 'Anna' for 安娜: one word on purpose, keep it
            elif any(norm_key(o) == py[0] for o in outs) or pinyin_like(en, py[1]):
                return py[1], "high", "", [v for v in {en, *variants} if norm_key(v) != py[0]]
        elif c.kind == "name" and (py := pinyin_forms(c.zh)) and norm_key(en) == py[0]:
            en = py[1]
        if c.kind == "address" and " " not in en and not re.search(r"[a-z][A-Z]", en):
            return en, "low", "address without its title", variants
    elif len(en) < 3:
        return en, "rejected", "not a usable term rendering", variants
    elif " " not in en and en.islower() and agree < 1.0:
        return en, "low", "single ordinary word, unstable", variants
    conf = "high" if agree >= 2 / 3 else "low"
    return en, conf, "" if conf == "high" else f"contexts disagree ({top_n}/{len(raw)})", variants


def dictionary_word(c: Candidate) -> bool:
    """Surname n-grams that are ordinary dictionary words (时间, 管理): not names."""
    import jieba.posseg as pseg

    tag = pseg.dt.word_tag_tab.get(c.zh)
    return c.pos == "surname_ngram" and tag is not None and not tag.startswith("nr")


def render(cands: list[Candidate], paragraphs: list[str], llm, k: int = 3,
           cache: dict | None = None) -> list[Drafted]:
    """cache: {zh: {"outputs": [...], "contexts": [...]}} reused and updated (model answers only)."""
    cache = {} if cache is None else cache
    jobs, owners = [], []
    for c in cands:
        if c.zh in cache:
            continue
        ctxs = contexts(c.zh, paragraphs, c.pair_ids, k)
        cache[c.zh] = {"outputs": [], "contexts": ctxs}
        for ctx in ctxs:
            jobs.append([{"role": "user", "content": CONTEXT_PROMPT.format(ctx=ctx, term=c.zh)}])
            owners.append(c.zh)
    if jobs:
        for zh, t in zip(owners, llm.chat_many(jobs, max_tokens=24)):
            cache[zh]["outputs"].append(t)
    drafted = []
    for c in cands:
        raw = cache[c.zh]["outputs"]
        en, conf, why, var = decide(c, raw)
        drafted.append(Drafted(c, en, [clean_rendering(o) for o in raw], cache[c.zh]["contexts"], conf, why, var))
    return drafted


# ---------------------------------------------------------------- assemble


def to_bible(drafted: list[Drafted], title: str, max_names: int = 400, max_terms: int = 150,
             max_address: int = 80) -> Bible:
    keep = [d for d in drafted if d.confidence == "high"]
    keep.sort(key=lambda d: -d.cand.count)
    seen: set[str] = set()
    uniq = []
    for d in keep:                                        # one English rendering -> its most frequent zh
        if d.en not in seen:
            seen.add(d.en)
            uniq.append(d)

    def entries(kind, n):
        return [Entry(zh=d.cand.zh, en=d.en, variants=d.variants) for d in uniq if d.cand.kind == kind][:n]

    return Bible(title_en=title, names=entries("name", max_names), terms=entries("term", max_terms),
                 style=Style(address=entries("address", max_address)))


def keep_existing(new: Bible, old: Bible) -> Bible:
    """Entries already in the existing draft win (they may be hand-edited); new ones are appended."""
    return merge_seed(new, old)


def review_md(title: str, drafted: list[Drafted]) -> str:
    lines = [f"# Bible review (from Chinese only): {title}", "",
             ("Fix `en` in the .draft.json, delete wrong entries, add `note`s for the main cast. Your edits are kept "
             "when you re-run on more chapters."), ""]
    order = [("Low confidence: check these (not in the bible yet; add by hand if right)", "low"),
             ("In the bible", "high"), ("Rejected", "rejected")]
    for title_, conf in order:
        group = sorted((d for d in drafted if d.confidence == conf), key=lambda d: -d.cand.count)
        lines += [f"## {title_} ({len(group)})", "", "| kind | zh | × | en | model said | why | example |",
                  "|---|---|---|---|---|---|---|"]
        for d in group:
            said = " / ".join(dict.fromkeys(d.outputs))
            ex = (d.contexts[0] if d.contexts else "").replace("|", "｜")[:50]
            lines.append(f"| {d.cand.kind} | {d.cand.zh} | {d.cand.count} | **{d.en}** | {said} | {d.reason} | {ex} |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    from local_llm import DEFAULT_GGUF, LocalLLM
    from novelflow_loader import slugify

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="folder of chapter .txt, a .txt, or a corpus .jsonl")
    ap.add_argument("--title", help="English title (default: from the corpus / folder name)")
    ap.add_argument("--out", type=Path, default=Path("data/bibles"))
    ap.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--contexts", type=int, default=3)
    ap.add_argument("--max-cands", type=int, default=800, help="most frequent candidates sent to the model")
    a = ap.parse_args(argv)

    title = a.title
    if not title and a.src.suffix == ".jsonl":
        title = json.loads(a.src.read_text(encoding="utf-8").split("\n", 1)[0])["novel"]
    title = title or a.src.stem
    paragraphs = read_paragraphs(a.src)
    cands = [c for c in collect_candidates(paragraphs) if not dictionary_word(c)]
    frag = fragments(cands, paragraphs)
    cands = [c for c in cands if c.zh not in frag]
    cands.sort(key=lambda c: -c.count)
    cands = cands[:a.max_cands]
    print(f"{title}: {len(paragraphs)} paragraphs, {len(cands)} candidates", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    slug = slugify(title)
    cache_path = a.out / f"{slug}.renderings.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    if any(c.zh not in cache for c in cands):
        with LocalLLM(a.gguf) as llm:
            drafted = render(cands, paragraphs, llm, a.contexts, cache)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        drafted = render(cands, paragraphs, None, a.contexts, cache)
    bible = to_bible(drafted, title)
    path = a.out / f"{slug}.draft.json"
    if path.exists():
        bible = keep_existing(bible, Bible.model_validate_json(path.read_text(encoding="utf-8")))
        print(f"  kept existing entries from {path}")
    path.write_text(bible.model_dump_json(indent=2), encoding="utf-8")
    (a.out / f"{slug}.review.md").write_text(review_md(title, drafted), encoding="utf-8")
    c = Counter(d.confidence for d in drafted)
    print(f"  {len(bible.names)} names, {len(bible.terms)} terms, {len(bible.style.address)} address "
          f"(high {c['high']}, low {c['low']}, rejected {c['rejected']}) -> {path}")


if __name__ == "__main__":
    main()
