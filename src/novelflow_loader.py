"""Load the novel-flow app database (Gemini zh->en translations) into aligned paragraph pairs.

    uv run python src/novelflow_loader.py data/raw/novel-flow/novel-flow.db --out data/corpus

Output (data/corpus/, gitignored):
    <novel_slug>.jsonl   one record per usable chapter, in chapter order:
                         {novel, novel_id, chapter, title_zh, title_en, url, split, pairs: [{zh, en, flag}]}
    report.json          per-novel counts and drop reasons

Alignment follows novel-flow's own storage format (zh split on newlines, en on blank lines), plus fixes
for what the app leaves in: the chapter title (often twice) at the top of both sides, end-of-chapter
markers, and authors' notes. Chapters whose paragraph counts still differ are dropped, not guessed.
The database is copied to a temp dir first, so the original (and its WAL) is never touched.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from cleaning import duplicate_keys, looks_omitted, looks_truncated, normalize_en, realign

CJK = re.compile(r"[㐀-鿿豈-﫿]")
END_ZH = re.compile(r"^[\s*_（(【\[]*本章完[\s*_)）】\]]*$")
END_EN = re.compile(
    r"^[\s*_（(【\[]*(?:this is )?(?:the )?end of (?:the |this )?chapter\.?[\s*_)）】\]]*$"
    r"|^[\s*_（(【\[]*chapter end(?:ed)?\.?[\s*_)）】\]]*$",
    re.IGNORECASE,
)
# authors' notes: vote/donation begging and thanks; dropped from both sides
AUTHOR_NOTE = re.compile(r"月票|推荐票|打赏|盟主|加更|求订阅|起点币|书友群|求收藏|求推荐")
CHAPTER_NUM = re.compile(r"第\s*(\d+)\s*章")
EN_CHAPTER_HEAD = re.compile(r"^(?:\d+\.\s*)?chapter\s*\d+", re.IGNORECASE)

# pair flags
OK, PASSTHROUGH, LEFTOVER_ZH, TOO_SHORT = "ok", "passthrough", "leftover_zh", "too_short"
OMISSION, DUP = "omission", "dup"   # likely dropped sentences; repeated source beyond the cap


def cjk_count(s: str) -> int:
    return len(CJK.findall(s))


def _norm(s: str | None) -> str:
    return re.sub(r"\s+", "", s or "").lower()


def _title_core(title: str) -> str:
    """'525.第525章 淘宝网的狼子野心' -> '第525章淘宝网的狼子野心' (drop the site's 'NNN.' prefix)."""
    return re.sub(r"^\d+\.", "", _norm(title))


def strip_zh_title(lines: list[str], title: str) -> list[str]:
    core = _title_core(title)
    if not core:
        return lines
    i = 0
    while i < min(len(lines), 3):
        n = _norm(lines[i])
        # the app's first line is the title, sometimes repeated inside the same line
        if core[:6] in n and len(n) <= 2 * len(_norm(title)) + 4:
            i += 1
        else:
            break
    return lines[i:]


def strip_en_title(paras: list[str], title_en: str | None) -> list[str]:
    t = _norm(title_en)
    i = 0
    while i < min(len(paras), 3):
        n = _norm(paras[i])
        if (t and n == t) or (EN_CHAPTER_HEAD.match(paras[i].strip()) and len(paras[i]) < 120):
            i += 1
        else:
            break
    return paras[i:]


def flag_pair(zh: str, en: str) -> str:
    n = cjk_count(zh)
    if n == 0:
        return PASSTHROUGH                      # '……', '***', numbers: copied, not translated
    if cjk_count(en) > 0.15 * max(len(en), 1):
        return LEFTOVER_ZH                      # Gemini failed, app stored (some) Chinese
    if n >= 25 and len(en) < 0.8 * n:
        return TOO_SHORT                        # app kept a best-effort attempt that failed validation
    return OK


@dataclass
class Chapter:
    novel: str
    novel_id: str
    chapter: int | None
    title_zh: str
    title_en: str
    url: str
    pairs: list[dict]
    split: str = "train"
    recovered: bool = False


def prepare(title: str, text: str, title_en: str | None, text_en: str | None):
    """Clean both sides into paragraph lists. Returns (zh, en, reason); zh/en are None on failure."""
    if not text_en or not text_en.strip():
        return None, None, "no_english"
    zh = [ln.strip() for ln in re.split(r"\n+", text) if ln.strip()]
    en = [p.strip() for p in re.split(r"\n\s*\n", text_en.strip()) if p.strip()]
    zh = strip_zh_title(zh, title)
    en = strip_en_title(en, title_en)
    zh = [z for z in zh if not END_ZH.match(z)]
    en = [normalize_en(e) for e in en if not END_EN.match(e)]
    if not zh:
        return None, None, "empty_source"
    if cjk_count(text_en) > 0.15 * len(text_en):
        return None, None, "mostly_untranslated"
    return zh, en, "ok"


def make_pairs(zh: list[str], en: list[str], index: list[tuple[int, int]] | None = None) -> list[dict]:
    """Pairs with their zh paragraph index `i` (gaps in i mark dropped/unaligned paragraphs)."""
    index = index if index is not None else list(zip(range(len(zh)), range(len(en))))
    return [{"zh": zh[i], "en": en[j], "flag": flag_pair(zh[i], en[j]), "i": i}
            for i, j in index if not AUTHOR_NOTE.search(zh[i])]


def align_chapter(title: str, text: str, title_en: str | None, text_en: str | None,
                  ratio: float | None = None) -> tuple[list[dict] | None, str]:
    """Return (pairs, reason). Equal paragraph counts align 1:1; otherwise, given the novel's
    en/zh length ratio, confident pairs are recovered by realignment (reason 'recovered')."""
    zh, en, reason = prepare(title, text, title_en, text_en)
    if zh is None:
        return None, reason
    if len(zh) == len(en):
        pairs, reason = make_pairs(zh, en), "ok"
    elif ratio is None:
        return None, "count_mismatch"
    else:
        idx = realign(zh, en, ratio)
        if len(idx) < max(5, 0.5 * len(zh)):
            return None, "realign_low"
        pairs, reason = make_pairs(zh, en, idx), "recovered"
    if not any(p["flag"] == OK for p in pairs):
        return None, "no_usable_pairs"
    return pairs, reason


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_") or "unknown"


@dataclass
class Report:
    novels: dict = field(default_factory=lambda: defaultdict(lambda: defaultdict(int)))

    def add(self, novel: str, key: str, n: int = 1):
        self.novels[novel][key] += n


def open_copy(db: Path) -> tuple[sqlite3.Connection, Path]:
    """Copy db (+ -wal/-shm) to a temp dir and open that, so the source files are never modified."""
    tmp = Path(tempfile.mkdtemp(prefix="novelflow_"))
    for suffix in ("", "-wal", "-shm"):
        src = Path(str(db) + suffix)
        if src.exists():
            shutil.copy2(src, tmp / (db.name + suffix))
    return sqlite3.connect(tmp / db.name), tmp


def novel_ratios(chapters: list[Chapter]) -> dict[str, float]:
    """Median English chars per Chinese char, per novel, over clean 1:1 pairs."""
    by: dict[str, list[float]] = defaultdict(list)
    for c in chapters:
        for p in c.pairs:
            n = cjk_count(p["zh"])
            if p["flag"] == OK and n >= 15:
                by[c.novel].append(len(p["en"]) / n)
    return {k: statistics.median(v) for k, v in by.items() if v}


def load(db: Path, dup_cap: int = 3) -> tuple[list[Chapter], Report]:
    conn, tmp = open_copy(db)
    try:
        novels = {nid: (title or orig or nid) for nid, title, orig in
                  conn.execute("select id, title, original_title from novels")}
        rows = list(conn.execute(
            "select url, title, text, english_title, english_text, novel_id from chapter_history"))
    finally:
        conn.close()
        shutil.rmtree(tmp, ignore_errors=True)

    rep = Report()
    chapters: list[Chapter] = []
    mismatched = []

    def keep(row, novel, pairs, recovered):
        url, title, _t, title_en, _e, nid = row
        m = CHAPTER_NUM.search(title or "")
        chapters.append(Chapter(novel, nid or "", int(m.group(1)) if m else None, title or "",
                                title_en or "", url, pairs, recovered=recovered))

    for row in rows:                                   # pass 1: clean 1:1 chapters
        novel = novels.get(row[5], row[5] or "unknown")
        rep.add(novel, "chapters")
        pairs, reason = align_chapter(row[1] or "", row[2] or "", row[3], row[4])
        if reason == "count_mismatch":
            mismatched.append((row, novel))
        elif pairs is None:
            rep.add(novel, f"drop_{reason}")
        else:
            keep(row, novel, pairs, False)
    ratios = novel_ratios(chapters)
    fallback = statistics.median(ratios.values()) if ratios else 4.5   # novels with no clean 1:1 chapter
    for row, novel in mismatched:                      # pass 2: recover what realignment can
        pairs, reason = align_chapter(row[1] or "", row[2] or "", row[3], row[4], ratios.get(novel, fallback))
        if pairs is None:
            rep.add(novel, f"drop_{reason}")
        else:
            keep(row, novel, pairs, True)
            rep.add(novel, "recovered_chapters")

    chapters.sort(key=lambda c: (c.novel, c.chapter is None, c.chapter or 0))
    for c in chapters:                                 # omission check needs the novel ratio
        for p in c.pairs:
            if p["flag"] == OK and (looks_omitted(p["zh"], p["en"], ratios.get(c.novel)) or looks_truncated(p["zh"], p["en"])):
                p["flag"] = OMISSION
    ok_pairs = [p for c in chapters for p in c.pairs if p["flag"] == OK]
    for k in duplicate_keys((p["zh"] for p in ok_pairs), cap=dup_cap):
        ok_pairs[k]["flag"] = DUP

    for c in chapters:
        rep.add(c.novel, "kept")
        for p in c.pairs:
            rep.add(c.novel, f"pairs_{p['flag']}")
            if p["flag"] == OK:
                rep.add(c.novel, "zh_chars_ok", cjk_count(p["zh"]))
                if c.recovered:
                    rep.add(c.novel, "pairs_ok_recovered")
    return chapters, rep


def assign_splits(chapters: list[Chapter], holdout_novels: set[str], test_frac: float = 0.05,
                  min_test: int = 10, gap: int = 3) -> None:
    """Per novel: the whole novel is 'test_novel' if held out; otherwise the last chapters are 'test',
    preceded by `gap` chapters marked 'gap' (excluded everywhere) so the test window never overlaps training.
    """
    by_novel: dict[str, list[Chapter]] = defaultdict(list)
    for c in chapters:
        by_novel[c.novel].append(c)
    for novel, chs in by_novel.items():
        chs.sort(key=lambda c: (c.chapter is None, c.chapter or 0))
        if novel in holdout_novels:
            for c in chs:
                c.split = "test_novel"
            continue
        n_test = max(min_test, round(test_frac * len(chs))) if len(chs) >= 4 * min_test else 0
        for i, c in enumerate(chs):
            k = len(chs) - i                     # 1 = last chapter
            c.split = "test" if k <= n_test else "gap" if k <= n_test + gap and n_test else "train"


def write(chapters: list[Chapter], rep: Report, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.jsonl"):
        f.unlink()
    by_novel: dict[str, list[Chapter]] = defaultdict(list)
    for c in chapters:
        by_novel[c.novel].append(c)
    summary = {}
    for novel, chs in by_novel.items():
        chs.sort(key=lambda c: (c.chapter is None, c.chapter or 0))
        with open(out / f"{slugify(novel)}.jsonl", "w", encoding="utf-8") as f:
            for c in chs:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        r = dict(rep.novels[novel])
        r["splits"] = dict(Counter(c.split for c in chs))
        r["ok_pairs_by_split"] = dict(Counter(c.split for c in chs for p in c.pairs if p["flag"] == OK))
        summary[novel] = r
    for novel, r in rep.novels.items():          # novels with nothing kept still appear in the report
        summary.setdefault(novel, dict(r))
    (out / "report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main(argv: list[str] | None = None) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from config import load_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("db", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/corpus"))
    a = ap.parse_args(argv)
    dcfg = load_config()["data"]
    chapters, rep = load(a.db)
    assign_splits(chapters, set(dcfg["holdout_novels"]), dcfg["test_frac"], dcfg["min_test_chapters"],
                  dcfg["gap_chapters"])
    summary = write(chapters, rep, a.out)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
