"""Draft a series bible per novel from aligned zh/en paragraph pairs (frequency + association heuristics).

    uv run python src/bible_builder.py data/corpus/biology_guy.jsonl --out data/bibles
    uv run python src/bible_builder.py data/corpus/*.jsonl --out data/bibles

For each novel writes:
    <slug>.draft.json   Bible (names, terms, forms of address; summary left for a teacher LLM or you)
    <slug>.review.md    every entry with its renderings and counts, inconsistencies first

How renderings are found: for a Chinese candidate, look at the English of the paragraphs that contain it
and pick the capitalized phrase (names) or word n-gram (terms) that is far more frequent there than in
the novel overall (coverage x lift). Pinyin matches (胥岸青 -> "Xu Anqing") are strong evidence and also
group spacing/hyphen variants ("Xu An Qing", "Xu An-qing") under one entry.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt import Bible, Entry, Style

# ~180 most common Chinese surnames (single-char) + a few rarer ones seen in web novels
SURNAMES = set(
    "王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈"
    "姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤"
    "常温康施文牛樊葛邢安齐易乔伍庞颜倪庄聂章鲁岳翟殷詹申欧耿关兰焦俞左柳甘祝包宁尚符舒阮柯纪梅童凌毕单季裴"
    "霍涂成苗谷盛曲翁冉骆蓝路游辛靳管柴蒙鲍华喻祁蒲房滕屈饶解牟艾尤阳时穆农司卓古吉缪简车项连芦麦褚娄窦戚"
    "岑景党宫费卜冷晏席卫米柏宗瞿桂全佟应臧闵苟邬边卞姬师和仇栾隋商刁沙荣巫寇桑郎甄丛仲虞敖巩明佘池查麻苑"
    "迟邝胥蔺蔚汲"
)
ADDRESS_PREFIX = "小老阿"
ADDRESS_SUFFIX = ("姐", "哥", "叔", "姨", "婶", "伯", "爷", "总", "董", "老师", "主任", "书记", "局长", "处长",
                  "厂长", "校长", "院长", "部长", "科长", "经理", "教授", "医生", "同志", "师傅", "老板", "队长")
PROPER_FLAGS = {"nr", "nrfg", "nrt", "ns", "nt", "nz"}
TERM_FLAGS = {"n", "nz", "j", "t"}   # nouns/abbreviations; idioms (l, i) belong in TL notes, not the bible
SHORT_TERM_FLAGS = {"j", "t"}   # 2-char terms only for abbreviations (团委) / fixed expressions
EN_STOP = {"a", "an", "the", "of", "to", "and", "or", "in", "on", "at", "for", "with", "by", "from", "as", "is", "was", "were", "be", "been", "he", "she", "it", "they", "his", "her", "its", "their", "them", "this", "that", "these", "those", "i", "you", "we", "me", "my", "your", "our", "not", "no", "but", "so", "if", "then", "than"}
_CJK_RUN = re.compile(r"[㐀-鿿]+")
_EN_TOK = re.compile(r"[A-Za-z][A-Za-z\-]*|[^A-Za-z\s]")
_CONNECT = {"of", "the", "and", "de", "van", "von", "la"}


# ---------------------------------------------------------------- english phrase extraction


def capitalized_spans(en: str, max_len: int = 4) -> set[str]:
    """All contiguous spans of a run of Capitalized tokens (connectors like 'of' allowed inside)."""
    toks = _EN_TOK.findall(en)
    spans: set[str] = set()
    run: list[str] = []

    def flush():
        while run and run[-1].lower() in _CONNECT:
            run.pop()
        for a in range(len(run)):
            if not run[a][0].isupper():
                continue
            for b in range(a, min(len(run), a + max_len)):
                if run[b][0].isupper():
                    spans.add(" ".join(run[a:b + 1]))
        run.clear()

    for t in toks:
        if t[0].isupper() and t[0].isalpha() or run and t.lower() in _CONNECT:
            run.append(t)
        else:
            flush()
    flush()
    return spans


def word_ngrams(en: str, n_max: int = 3) -> set[str]:
    words = re.findall(r"[a-z][a-z\-']*", en.lower())
    out = set()
    for n in range(1, n_max + 1):
        for i in range(len(words) - n + 1):
            g = words[i:i + n]
            if g[0] in EN_STOP or g[-1] in EN_STOP:
                continue
            out.add(" ".join(g))
    return out


def restore_case(phrase: str, texts: Iterable[str]) -> str:
    """Most common original casing of a lowercased phrase ('peking university' -> 'Peking University')."""
    rx = re.compile(rf"(?<![A-Za-z]){re.escape(phrase)}(?![A-Za-z])", re.IGNORECASE)
    seen = Counter(m.group(0) for t in texts for m in rx.finditer(t))
    if not seen:
        return phrase
    best = seen.most_common(1)[0][0]
    return best if not (best[0].isupper() and best[1:].islower() and " " not in best and seen[best.lower()] > 0) else best.lower()


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def pinyin_forms(zh: str) -> tuple[str, str] | None:
    """(normalized key, display form) for a name: 胥岸青 -> ('xuanqing', 'Xu Anqing')."""
    from pypinyin import Style as PStyle
    from pypinyin import lazy_pinyin

    syl = lazy_pinyin(zh, style=PStyle.NORMAL, errors="ignore")
    if len(syl) != len(zh) or not all(syl):
        return None
    disp = syl[0].capitalize() + ("" if len(syl) == 1 else " " + "".join(syl[1:]).capitalize())
    return norm_key("".join(syl)), disp


# ---------------------------------------------------------------- candidates


@dataclass
class Candidate:
    zh: str
    kind: str                       # name | address | term
    count: int = 0
    pair_ids: list[int] = field(default_factory=list)
    pos: str = ""


def _surname_ngrams(text: str) -> Iterable[str]:
    for run in _CJK_RUN.findall(text):
        for i, ch in enumerate(run):
            if ch in SURNAMES:
                for n in (2, 3):
                    if i + n <= len(run):
                        yield run[i:i + n]


_ADDRESS_RE = re.compile(
    rf"[{ADDRESS_PREFIX}][{''.join(SURNAMES)}]|[{''.join(SURNAMES)}](?:{'|'.join(ADDRESS_SUFFIX)})")


def collect_candidates(zh_texts: Sequence[str], min_name: int = 8, min_term: int = 10,
                       max_ids: int = 400, min_keyness: float = 10.0, min_address: int = 3) -> list[Candidate]:
    import jieba
    import jieba.posseg as pseg

    jieba.setLogLevel(logging.ERROR)
    proper: Counter[str] = Counter()
    terms: Counter[str] = Counter()
    pos_of: dict[str, str] = {}
    sur: Counter[str] = Counter()
    addr: Counter[str] = Counter()
    ids: dict[str, list[int]] = defaultdict(list)
    n_all = 0

    def note(word: str, i: int):
        lst = ids[word]
        if len(lst) < max_ids and (not lst or lst[-1] != i):
            lst.append(i)

    for i, z in enumerate(zh_texts):
        for w, f in pseg.cut(z):
            if _CJK_RUN.fullmatch(w):
                n_all += 1
            if len(w) < 2 or not _CJK_RUN.fullmatch(w):
                continue
            if f in PROPER_FLAGS:
                proper[w] += 1
                pos_of.setdefault(w, f)
                note(w, i)
            elif f in TERM_FLAGS and (len(w) >= 2 if f in SHORT_TERM_FLAGS else len(w) >= 3):
                terms[w] += 1
                pos_of.setdefault(w, f)
                note(w, i)
        for g in set(_surname_ngrams(z)):
            sur[g] += 1
        for m in set(_ADDRESS_RE.findall(z)):
            addr[m] += 1
            note(m, i)

    # surname n-grams: second pass only for frequent ones (memory)
    keep_sur = {g for g, c in sur.items() if c >= min_name and g not in proper}
    for i, z in enumerate(zh_texts):
        for g in set(_surname_ngrams(z)) & keep_sur:
            note(g, i)

    cands: dict[str, Candidate] = {}
    for w, c in proper.items():
        if c >= min_name:
            cands[w] = Candidate(w, "name", c, ids[w], pos_of[w])
    for g in keep_sur:
        cands.setdefault(g, Candidate(g, "name", sur[g], ids[g], "surname_ngram"))
    for a, c in addr.items():
        if c >= min_address:
            cands[a] = Candidate(a, "address", c, ids[a], "address")
    # keep terms that are unusually frequent in this novel vs general Chinese (后世 ~8x; 事实上 ~3x)
    freq, total = jieba.dt.FREQ, jieba.dt.total
    n_words = n_all or 1
    for w, c in terms.items():
        keyness = (c / n_words) / ((freq.get(w, 0) + 5) / total)
        need = min_keyness * (1.5 if pos_of[w] == "t" else 1.0)   # time words only when distinctive (后世)
        if c >= min_term and w not in cands and keyness >= need:
            cands[w] = Candidate(w, "term", c, ids[w], pos_of[w])

    # drop a candidate that is mostly just part of a longer one (胥岸 inside 胥岸青)
    out = []
    for c in cands.values():
        if any(o is not c and c.zh in o.zh and o.count >= 0.8 * c.count for o in cands.values()):
            continue
        out.append(c)
    return out


# ---------------------------------------------------------------- association


@dataclass
class Rendering:
    en: str
    count: int
    coverage: float
    lift: float


def _ranked(phrase_sets: Sequence[set[str]], ids: Sequence[int], df: Counter, n_total: int,
            min_lift: float) -> list[Rendering]:
    c: Counter[str] = Counter()
    for i in ids:
        c.update(phrase_sets[i])
    out = []
    for ph, k in c.items():
        cov = k / len(ids)
        lift = cov / (df[ph] / n_total)
        # main characters are everywhere, so their lift is low: accept high coverage with modest lift
        if k >= 2 and (lift >= min_lift or (cov >= 0.6 and lift >= 1.5)):
            out.append(Rendering(ph, k, cov, lift))
    out.sort(key=lambda r: (-r.count, -r.lift))
    return out


@dataclass
class Drafted:
    entry: Entry
    kind: str
    count: int
    renderings: list[Rendering]
    confidence: str


def _contains(big: str, small: str) -> bool:
    return big != small and re.search(rf"(?<![A-Za-z]){re.escape(small)}(?![A-Za-z])", big) is not None


def choose(c: Candidate, ranked: list[Rendering], common: set[str], phrase_sets: Sequence[set[str]],
           df: Counter,
           min_cov_name: float = 0.4, min_cov_term: float = 0.5) -> Drafted | None:
    ranked = [r for r in ranked if r.en.lower() not in common]
    # prefer the longest phrase when its count is close ('Los' -> 'Los Angeles', 'Korea' -> 'South Korea')
    ranked = [r for r in ranked if not any(_contains(o.en, r.en) and o.count >= 0.75 * r.count for o in ranked)]
    if not ranked:
        return None
    py = pinyin_forms(c.zh) if c.kind == "name" else None
    pin = [r for r in ranked if py and norm_key(r.en) == py[0]]
    best0 = max(pin, key=lambda r: r.count) if pin else ranked[0]
    with_best = [i for i in c.pair_ids if best0.en in phrase_sets[i]]

    def exclusive(r: Rendering) -> bool:
        """True variants rarely share a paragraph with the main rendering; co-occurring entities do."""
        both = sum(1 for i in with_best if r.en in phrase_sets[i])
        return both <= 0.2 * r.count

    def own(r: Rendering) -> bool:
        """Most of this phrase's paragraphs belong to this candidate (not another character's name)."""
        return r.coverage * c.count / max(df[r.en], 1) >= 0.5

    def same_word(a: str, b: str) -> bool:
        """Inflections are not variants: Asia/Asian, Democrat/Democrats."""
        ka, kb = norm_key(a), norm_key(b)
        return ka != kb and (ka.startswith(kb) or kb.startswith(ka)) and abs(len(ka) - len(kb)) <= 3

    alts = [r for r in ranked if r is not best0 and r not in pin and r.coverage >= 0.15 and r.lift >= 30
            and not _contains(best0.en, r.en) and not _contains(r.en, best0.en) and exclusive(r) and own(r)
            and not same_word(r.en, best0.en)]
    pool = list({r.en: r for r in [best0, *pin, *alts]}.values())
    pool = [r for r in pool if not any(_contains(o.en, r.en) for o in pool)]   # drop sub-spans of variants
    groups: dict[str, list[Rendering]] = defaultdict(list)
    for r in pool:
        groups[norm_key(r.en)].append(r)
    top = max(groups.values(), key=lambda g: sum(r.count for r in g))
    best = max(top, key=lambda r: r.count)
    variants = [r for r in pool if r is not best]
    confirmed = bool(pin)
    if not confirmed:
        if c.kind == "name" and c.pos == "surname_ngram":
            return None                             # n-gram without pinyin support: too risky
        if best.coverage < (min_cov_term if c.kind == "term" else min_cov_name):
            return None
    total_cov = min(1.0, sum(r.coverage for r in [best, *variants]))
    conf = "high" if confirmed or (total_cov >= 0.6 and best.lift >= 20) else "low"
    return Drafted(Entry(zh=c.zh, en=best.en, variants=[v.en for v in variants]), c.kind, c.count,
                   [best, *variants], conf)


def build(chapters: Sequence[dict], novel: str, max_names: int = 400, max_terms: int = 150,
          max_address: int = 80, teacher=None) -> tuple[Bible, list[Drafted]]:
    # condensed (abridged) translations still spell names reliably, so they count for name mining
    pairs = [p for ch in chapters for p in ch["pairs"] if p["flag"] in ("ok", "condensed")]
    zh = [p["zh"] for p in pairs]
    en = [p["en"] for p in pairs]
    caps = [capitalized_spans(e) for e in en]
    df_caps: Counter[str] = Counter(s for ss in caps for s in ss)
    # common words: capitalized mostly because they start sentences ('The', 'He', 'But')
    low: Counter[str] = Counter(w for e in en for w in re.findall(r"\b[a-z][a-z\-]*\b", e))
    common = {s.lower() for s, k in df_caps.items() if " " not in s and low[s.lower()] >= 0.3 * k}

    cands = collect_candidates(zh)
    drafted: list[Drafted] = []
    term_cands = [c for c in cands if c.kind == "term"]
    for c in cands:
        if c.kind == "term" or not c.pair_ids:
            continue
        d = choose(c, _ranked(caps, c.pair_ids, df_caps, len(pairs), 8.0), common, caps, df_caps)
        if d:
            drafted.append(d)
    if term_cands:                                  # word n-grams only for term candidates' pairs (memory)
        need = sorted({i for c in term_cands for i in c.pair_ids})
        grams = {i: word_ngrams(en[i]) for i in need}
        vocab = {g for gs in grams.values() for g in gs}
        df_g: Counter[str] = Counter()
        for e in en:
            df_g.update(word_ngrams(e) & vocab)
        sets = defaultdict(set, grams)
        for c in term_cands:
            d = choose(c, _ranked(sets, c.pair_ids, df_g, len(pairs), 20.0), set(), sets, df_g)
            if d and len(d.entry.en) >= 3:
                d.entry.en = restore_case(d.entry.en, (en[i] for i in c.pair_ids))
                d.entry.variants = [restore_case(v, (en[i] for i in c.pair_ids)) for v in d.entry.variants]
                drafted.append(d)

    # one English rendering -> one entry: keep the most frequent zh (家族 'Westeros' loses to 维斯特)
    drafted.sort(key=lambda d: (d.confidence != "high", -d.count))
    seen_en: set[str] = set()
    drafted = [d for d in drafted if not (d.entry.en in seen_en or seen_en.add(d.entry.en))]
    # an English rendering that is another entry's canonical form is not a variant of this one
    canon = {d.entry.en for d in drafted}
    for d in drafted:
        d.entry.variants = [v for v in d.entry.variants if v not in canon]
    drafted.sort(key=lambda d: -d.count)
    def informative(d: Drafted) -> bool:
        """Single lowercase words ('catalyst') teach nothing and are often truncated phrases ('associate');
        a form of address must keep its title ('Dean Liu', not 'Liu')."""
        if d.kind == "term":
            return " " in d.entry.en or d.entry.en[0].isupper()
        if d.kind == "address":
            return " " in d.entry.en
        return True

    for d in drafted:
        if d.confidence == "high" and not informative(d):
            d.confidence = "uninformative"
    names = [d for d in drafted if d.kind == "name" and d.confidence == "high"][:max_names]
    terms = [d for d in drafted if d.kind == "term" and d.confidence == "high"][:max_terms]
    address = [d for d in drafted if d.kind == "address" and d.confidence == "high"][:max_address]
    rejected = [d for d in drafted if d.confidence != "high"]

    summary = ""
    if teacher is not None:
        top = ", ".join(f"{d.entry.zh}={d.entry.en}" for d in names[:15])
        summary = teacher.complete(
            f"Novel '{novel}'. Main characters (zh=en): {top}. Write a 2-4 sentence English summary of who's "
            f"who for a translator. If unsure, say less.") or ""
    bible = Bible(title_en=novel, names=[d.entry for d in names], terms=[d.entry for d in terms],
                  style=Style(address=[d.entry for d in address]), summary=summary)
    return bible, names + terms + address, rejected


def merge_seed(bible: Bible, seed: Bible) -> Bible:
    """Hand-written seed entries win: same zh replaces the auto entry (keeping auto variants not equal to it)."""
    def merge(auto: list[Entry], manual: list[Entry]) -> list[Entry]:
        by = {e.zh: e for e in auto}
        out = []
        for m in manual:
            a = by.pop(m.zh, None)
            extra = [v for v in ([a.en, *a.variants] if a else []) if v != m.en and v not in m.variants]
            out.append(m.model_copy(update={"variants": [*m.variants, *extra]}))
        return out + [e for e in auto if e.zh in by]

    style = bible.style.model_copy(update={
        "address": merge(bible.style.address, seed.style.address),
        "notes": list(dict.fromkeys([*seed.style.notes, *bible.style.notes])),
        "keep_pinyin_names": seed.style.keep_pinyin_names, "tl_notes_allowed": seed.style.tl_notes_allowed})
    return bible.model_copy(update={
        "names": merge(bible.names, seed.names), "terms": merge(bible.terms, seed.terms), "style": style,
        "summary": seed.summary or bible.summary, "title_zh": seed.title_zh or bible.title_zh})


def review_md(novel: str, drafted: Sequence[Drafted], rejected: Sequence[Drafted] = ()) -> str:
    lines = [f"# Bible review: {novel}", "",
             "Edit the .draft.json: fix `en`, delete wrong entries, add `note`s for the main cast, write the `summary`.",
             "Variants of **names** are rewritten to `en` in training data; variants of terms/address are only listed.", ""]

    def table(title: str, group: Sequence[Drafted]):
        nonlocal lines
        lines += [f"## {title} ({len(group)})", "", "| kind | zh | chosen en | seen as (paragraphs) |", "|---|---|---|---|"]
        for d in group:
            seen = ", ".join(f"{r.en} ×{r.count}" for r in d.renderings)
            lines.append(f"| {d.kind} | {d.entry.zh} | **{d.entry.en}** | {seen} |")
        lines.append("")

    table("Inconsistent renderings (picked the most frequent)", [d for d in drafted if d.entry.variants])
    table("Consistent", [d for d in drafted if not d.entry.variants])
    table("Rejected (low confidence or uninformative; not in the bible, add by hand if right)", rejected)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    from novelflow_loader import slugify

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", nargs="+", type=Path, help="data/corpus/<novel>.jsonl file(s)")
    ap.add_argument("--out", type=Path, default=Path("data/bibles"))
    ap.add_argument("--min-chapters", type=int, default=20)
    ap.add_argument("--seed-dir", type=Path, default=Path("configs/bibles"),
                    help="hand-written <slug>.seed.json files merged over the draft (yours win)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    by_novel: dict[str, list[dict]] = defaultdict(list)      # one novel may span files (Gemini + ChatGPT)
    for f in a.corpus:
        for line in f.open(encoding="utf-8"):
            c = json.loads(line)
            by_novel[c["novel"]].append(c)
    for novel, chapters in by_novel.items():
        if len(chapters) < a.min_chapters:
            print(f"skip {novel}: {len(chapters)} chapters")
            continue
        bible, drafted, rejected = build(chapters, novel)
        slug = slugify(novel)
        seed = a.seed_dir / f"{slug}.seed.json"
        if seed.exists():
            bible = merge_seed(bible, Bible.model_validate_json(seed.read_text(encoding="utf-8")))
            print(f"  merged seed {seed}")
        (a.out / f"{slug}.draft.json").write_text(bible.model_dump_json(indent=2), encoding="utf-8")
        (a.out / f"{slug}.review.md").write_text(review_md(novel, drafted, rejected), encoding="utf-8")
        nv = sum(1 for d in drafted if d.entry.variants)
        print(f"{novel}: {len(bible.names)} names, {len(bible.terms)} terms, {len(bible.style.address)} address, "
              f"{nv} with variants -> {a.out / slug}.draft.json")


if __name__ == "__main__":
    main()
