"""Corpus cleaning: punctuation normalization, omission checks, duplicate capping, and length-based
realignment of chapters whose paragraph counts don't match.

All functions are pure and work on plain strings/lists so they can be tested in isolation.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence

CJK = re.compile(r"[㐀-鿿豈-﫿]")


def cjk_count(s: str) -> int:
    return len(CJK.findall(s))


# ---------------------------------------------------------------- punctuation

_EN_MAP = str.maketrans({
    "“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"',
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "，": ", ", "。": ". ", "！": "! ", "？": "? ", "：": ": ", "；": "; ", "（": " (", "）": ") ",
})


def normalize_en(s: str) -> str:
    """One house style for English targets (matches what ~95% of the corpus already uses):
    straight quotes, '...' for ellipses, a single em dash, *italics* kept, **bold** -> plain.
    """
    s = s.translate(_EN_MAP)
    s = re.sub(r"…+", "...", s)
    s = re.sub(r"\.{4,}", "...", s)
    s = re.sub(r"—{2,}|(?<=\w)--(?=\w)|\s--\s", lambda m: " — " if m.group(0).startswith(" ") else "—", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)        # bold is emphasis the source never has
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r" +([,.!?;:])(?=\s|$)", r"\1", s)
    return s.strip()


# ---------------------------------------------------------------- omission check

_ZH_SENT = re.compile(r"[。！？!?]+[”’」』]?|…{2,}")
_EN_ABBR = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Sr|Jr|vs|etc|No|U\.S|U\.K|a\.m|p\.m)\.", re.IGNORECASE)
_EN_SENT = re.compile(r"(?:\.{3}|[.!?]+)(?=[\s\"')\]*]|$)")


def sentence_counts(zh: str, en: str) -> tuple[int, int]:
    return len(_ZH_SENT.findall(zh)), len(_EN_SENT.findall(_EN_ABBR.sub("", en)))


def looks_omitted(zh: str, en: str, novel_ratio: float | None = None) -> bool:
    """True when the English likely dropped sentences.

    English normally has >= as many sentences as Chinese (Chinese chains clauses with commas),
    so clearly fewer English sentences is a strong signal. A length far below the novel's typical
    en-chars-per-zh-char ratio is the second signal for long paragraphs.
    """
    zs, es = sentence_counts(zh, en)
    if zs >= 4 and es < 0.5 * zs:
        return True
    n = cjk_count(zh)
    return bool(novel_ratio and n >= 40 and len(en) < 0.4 * novel_ratio * n)


_ZH_END = re.compile(r"[。！？!?…”」』）)]\s*$")
_EN_END = re.compile(r"[.!?\"'*)…:;—\]]\s*$")


def looks_truncated(zh: str, en: str) -> bool:
    """The Chinese ends a sentence but the English stops mid-sentence (a cut-off Gemini reply)."""
    return bool(_ZH_END.search(zh)) and not _EN_END.search(en)


# ---------------------------------------------------------------- duplicates


def duplicate_keys(texts: Iterable[str], cap: int = 3) -> set[int]:
    """Indices (in iteration order) of occurrences beyond the first `cap` of an identical source text."""
    seen: Counter[str] = Counter()
    over: set[int] = set()
    for i, t in enumerate(texts):
        k = re.sub(r"\s+", "", t)
        seen[k] += 1
        if seen[k] > cap:
            over.add(i)
    return over


# ---------------------------------------------------------------- realignment

# beads: (zh paragraphs, en paragraphs) -> fixed penalty
_BEADS = {(1, 1): 0.0, (2, 1): 1.0, (1, 2): 1.0, (1, 0): 1.6, (0, 1): 1.6}
_MAX_LOG_DEV = math.log(2.2)   # a kept 1-1 pair may deviate at most 2.2x from the expected length
_TRUNC_COST = 0.2              # per untranslated trailing zh paragraph


def _zlen(z: str) -> float:
    return cjk_count(z) or len(z) / 2


def _match_cost(zl: float, el: float, ratio: float) -> float:
    x = math.log((el + 20) / (ratio * zl + 20))
    return x * x / 0.12


def realign(zh: Sequence[str], en: Sequence[str], ratio: float) -> list[tuple[int, int]]:
    """Gale-Church-style DP over paragraph lengths. Returns (zh_index, en_index) for confident 1-1 beads.

    `ratio` is the novel's median en-chars per zh-char. Typical cases it recovers:
    a truncated translation (trailing zh paragraphs with no English), a dropped or extra paragraph
    in the middle. Beads other than 1-1 are discarded rather than merged.
    """
    n, m = len(zh), len(en)
    zl = [_zlen(z) for z in zh]
    el = [float(len(e)) for e in en]
    INF = float("inf")
    cost = [[INF] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            c0 = cost[i][j]
            if c0 == INF:
                continue
            for (a, b), pen in _BEADS.items():
                ii, jj = i + a, j + b
                if ii > n or jj > m:
                    continue
                c = c0 + pen + (_match_cost(sum(zl[i:ii]), sum(el[j:jj]), ratio) if a and b else 0.0)
                if c < cost[ii][jj]:
                    cost[ii][jj] = c
                    back[ii][jj] = (a, b)
    # truncated translations are the common real case: let the path end early on the zh side,
    # paying a small per-paragraph cost, instead of forcing interior skips
    i = min(range(n + 1), key=lambda k: cost[k][m] + _TRUNC_COST * (n - k))
    beads: list[tuple[int, int, int, int]] = [(k, m, 1, 0) for k in range(n - 1, i - 1, -1)]
    j = m
    while i or j:
        a, b = back[i][j]  # type: ignore[misc]
        beads.append((i - a, j - b, a, b))
        i, j = i - a, j - b
    beads.reverse()
    out = []
    for k, (i, j, a, b) in enumerate(beads):
        if (a, b) != (1, 1):
            continue
        if abs(math.log((el[j] + 20) / (ratio * zl[i] + 20))) > _MAX_LOG_DEV:
            continue
        # last English paragraph right before a run of untranslated zh: often cut mid-sentence
        rest = beads[k + 1:]
        if rest and all(bb == 0 for _, _, _, bb in rest) and not re.search(r"[.!?\"'*)…]\s*$", en[j]):
            continue
        out.append((i, j))
    return out
