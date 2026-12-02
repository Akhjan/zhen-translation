"""Load exported ChatGPT translation conversations (data/chinese_to_english_translations/*.md).

    uv run python src/chatgpt_loader.py data/chinese_to_english_translations --out data/corpus

Each file holds passages:  ## Passage N / ### Chinese (source) / ### English (translation).
Most 2025 translations are abridged (paragraphs merged, details dropped), so pairs are kept only when
they look faithful: realigned 1-1, English length near what a full translation needs, and no fewer
sentences than the Chinese. Everything else is flagged `condensed` and never used as a target.

Writes <novel_slug>.chatgpt.jsonl next to the Gemini corpus, same record format plus "source" and
"year". Chapters inside the Gemini corpus's test/gap ranges are skipped, so test data never leaks in.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cleaning import cjk_count, looks_omitted, looks_truncated, normalize_en, realign, sentence_counts
from novelflow_loader import AUTHOR_NOTE, END_EN, END_ZH, OK, PASSTHROUGH, Chapter, slugify

CONDENSED = "condensed"
PASSAGE_RE = re.compile(
    r"## Passage (\d+)\s*\n+### Chinese \(source\)\s*\n(.*?)\n### English \(translation\)\s*\n(.*?)(?=\n## Passage \d+|\Z)",
    re.DOTALL)
REFUSAL_RE = re.compile(r"can.?t (translate|help|assist|continue)|cleaned[- ]up|toned[- ]down|sanitized|"
                        r"I'?m sorry|^sorry\b|cannot comply|polished version|summar(y|ize) (of|instead)", re.IGNORECASE | re.MULTILINE)
CHATTY_RE = re.compile(r"^(let me know|if you('d| would) like|would you like|want me to|here('s| is) (the|a) "
                       r"(translation|full)|i('ve| have) (kept|translated|preserved))", re.IGNORECASE)
ZH_TITLE_RE = re.compile(r"^\s*(?:\d+\.)?\s*第\s*(\d+)\s*章")
EN_TITLE_RE = re.compile(r"^[#*\s]*(?:chapter\s*\d+|第\s*\d+\s*章)", re.IGNORECASE)
SEPARATOR_RE = re.compile(r"^[-*_=\s]{3,}$")
# protagonists of novels that have no Gemini corpus / bible yet
NEW_NOVELS = {"Shi Lei": "Black Card (Shi Lei)", "Dong Xuebin": "Dong Xuebin"}
FAITHFUL_MIN_RATIO = 3.3   # en chars per zh char a full translation needs (~0.75x Gemini's ~4.4)


def parse_file(path: Path) -> list[dict]:
    year = path.name[:4]
    out = []
    for m in PASSAGE_RE.finditer(path.read_text(encoding="utf-8")):
        out.append({"file": path.name, "passage": int(m.group(1)), "year": year,
                    "zh_raw": m.group(2).strip(), "en_raw": m.group(3).strip()})
    return out


def is_refusal(en_raw: str) -> bool:
    return bool(REFUSAL_RE.search(en_raw[:600]))


def clean_sides(zh_raw: str, en_raw: str) -> tuple[list[str], list[str], int | None]:
    zh = [ln.strip() for ln in zh_raw.split("\n") if ln.strip()]
    chapter = None
    if zh and (m := ZH_TITLE_RE.match(zh[0])):
        chapter = int(m.group(1))
        zh = zh[1:]
    zh = [z for z in zh if not END_ZH.match(z)]
    en = [p.strip() for p in re.split(r"\n\s*\n", en_raw) if p.strip()]
    while en and (EN_TITLE_RE.match(en[0]) and len(en[0]) < 150):
        en = en[1:]
    en = [e for e in en if not SEPARATOR_RE.match(e) and not END_EN.match(e)]
    while en and CHATTY_RE.match(en[-1]):
        en = en[:-1]
    return zh, [normalize_en(e) for e in en], chapter


def identify(passages: list[dict], bibles: dict[str, list[str]], top_en_names: dict[str, Counter]) -> None:
    """Set p['novel']: passage-level bible match if strong, else the file's majority, else a known protagonist."""
    for p in passages:
        hits = {nv: sum(n in p["zh_raw"] for n in names) for nv, names in bibles.items()}
        nv, h = max(hits.items(), key=lambda x: x[1]) if hits else (None, 0)
        p["novel"] = nv if h >= 3 else None
    by_file: dict[str, list[dict]] = defaultdict(list)
    for p in passages:
        by_file[p["file"]].append(p)
    for fn, ps in by_file.items():
        known = Counter(p["novel"] for p in ps if p["novel"])
        label = None
        if known and sum(known.values()) >= 0.3 * len(ps):
            label = known.most_common(1)[0][0]
        else:
            top3 = [n for n, _ in top_en_names[fn].most_common(3)]
            label = next((novel for name, novel in NEW_NOVELS.items() if name in top3), None)
        for p in ps:
            p["novel"] = p["novel"] or label


def faithful(zh: str, en: str) -> bool:
    n = cjk_count(zh)
    if n < 10:
        return True
    zs, es = sentence_counts(zh, en)
    return len(en) >= FAITHFUL_MIN_RATIO * n and es >= zs


def build_chapters(passages: list[dict], blocked: dict[str, set[int]]) -> tuple[list[Chapter], Counter]:
    rep: Counter = Counter()
    by_novel_ratio: dict[str, list[float]] = defaultdict(list)
    prepared = []
    for p in passages:
        rep["passages"] += 1
        if p["novel"] is None:
            rep["drop_unknown_novel"] += 1
            continue
        if is_refusal(p["en_raw"]):
            rep["drop_refusal"] += 1
            continue
        zh, en, ch = clean_sides(p["zh_raw"], p["en_raw"])
        if len(zh) < 3 or not en:
            rep["drop_empty"] += 1
            continue
        if ch is not None and ch in blocked.get(p["novel"], set()):
            rep["drop_in_test_range"] += 1
            continue
        by_novel_ratio[p["novel"]].append(sum(len(e) for e in en) / max(1, sum(cjk_count(z) for z in zh)))
        prepared.append((p, zh, en, ch))
    ratios = {k: statistics.median(v) for k, v in by_novel_ratio.items()}

    chapters = []
    for p, zh, en, ch in prepared:
        pairs = []
        for i, j in realign(zh, en, ratios[p["novel"]]):
            z, e = zh[i], en[j]
            if AUTHOR_NOTE.search(z):
                continue
            if cjk_count(z) == 0:
                flag = PASSTHROUGH
            elif not faithful(z, e):
                flag = CONDENSED
            elif looks_omitted(z, e) or looks_truncated(z, e):
                flag = "omission"
            else:
                flag = OK
            pairs.append({"zh": z, "en": e, "flag": flag, "i": i})
            rep[f"pairs_{flag}"] += 1
        rep["zh_paragraphs"] += len(zh)
        if not any(x["flag"] == OK for x in pairs):
            rep["drop_no_faithful_pairs"] += 1
            continue
        c = Chapter(p["novel"], "", ch, f"第{ch}章" if ch else "", "", f"chatgpt:{p['file']}#{p['passage']}",
                    pairs, split="train", recovered=True)
        chapters.append((c, p["year"]))
        rep["kept"] += 1
    return chapters, rep


def blocked_chapters(corpus_dir: Path) -> dict[str, set[int]]:
    """Chapters in the Gemini corpus's test/gap/test_novel splits, per novel."""
    out: dict[str, set[int]] = defaultdict(set)
    for f in corpus_dir.glob("*.jsonl"):
        if f.name.endswith(".chatgpt.jsonl"):
            continue
        for line in f.open(encoding="utf-8"):
            c = json.loads(line)
            if c["split"] != "train" and c["chapter"] is not None:
                out[c["novel"]].add(c["chapter"])
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/corpus"))
    ap.add_argument("--bibles", type=Path, default=Path("data/bibles"))
    a = ap.parse_args(argv)

    bibles = {}
    for f in a.bibles.glob("*.draft.json"):
        b = json.loads(f.read_text(encoding="utf-8"))
        bibles[b["title_en"]] = [e["zh"] for e in b["names"][:60]]
    passages, top_en = [], {}
    for f in sorted(a.src.glob("*.md")):
        if f.name == "INDEX.md":
            continue
        ps = parse_file(f)
        passages += ps
        top_en[f.name] = Counter(n for p in ps for n in re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", p["en_raw"]))
    identify(passages, bibles, top_en)
    chapters, rep = build_chapters(passages, blocked_chapters(a.out))

    for f in a.out.glob("*.chatgpt.jsonl"):
        f.unlink()
    by_novel: dict[str, list] = defaultdict(list)
    for c, year in chapters:
        by_novel[c.novel].append((c, year))
    summary = {"overall": dict(rep), "novels": {}}
    for novel, items in by_novel.items():
        items.sort(key=lambda x: (x[0].chapter is None, x[0].chapter or 0))
        with open(a.out / f"{slugify(novel)}.chatgpt.jsonl", "w", encoding="utf-8") as fh:
            for c, year in items:
                fh.write(json.dumps({**asdict(c), "source": "chatgpt", "year": year}, ensure_ascii=False) + "\n")
        flags = Counter(p["flag"] for c, _ in items for p in c.pairs)
        summary["novels"][novel] = {"chapters": len(items), **{f"pairs_{k}": v for k, v in flags.items()},
                                    "zh_chars_ok": sum(cjk_count(p["zh"]) for c, _ in items for p in c.pairs
                                                       if p["flag"] == OK)}
    (a.out / "report.chatgpt.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
