"""Training-time augmentation that teaches the student to FOLLOW the bible instead of memorizing names.

- swap_names: change an entry's English rendering consistently in the bible, the target and the
  window translations, so the only way to get it right is to read the bible.
- drop_entries: remove some bible entries, so the model copes with an incomplete bible.
"""
from __future__ import annotations

import random
import re
from collections.abc import Sequence

from prompt import Bible, Entry, Pair

_GIVEN = ["Ethan", "Lily", "Marcus", "Grace", "Victor", "Iris", "Leon", "Clara", "Owen", "Mia",
          "Felix", "Nora", "Adrian", "Ivy", "Julian", "Hazel", "Simon", "Ruby", "Oscar", "Vera"]


def _variants(en: str, rng: random.Random) -> list[str]:
    """Plausible alternative renderings of a name (or term) that differ visibly from the original."""
    toks = en.split()
    out: list[str] = []
    if len(toks) == 2:
        a, b = toks
        out.append(f"{b} {a}")                                   # given-name-first
        syl = re.findall(r"[A-Z][a-z]*", b)
        if len(syl) == 1 and len(b) > 4:                         # Anqing -> An-qing
            out.append(f"{a} {b[:2]}-{b[2:].lower()}")
        out.append(f"{rng.choice(_GIVEN)} {a}")                  # English given name + surname
    out.append(rng.choice(_GIVEN))
    return [v for v in out if v != en]


def _replace(text: str, old: str, new: str) -> str:
    return re.sub(rf"(?<![A-Za-z]){re.escape(old)}(?![A-Za-z])", new, text)


def swap_names(bible: Bible, current: Sequence[str], target: Sequence[str], previous: Sequence[Pair] = (),
               rng: random.Random | None = None, p: float = 0.3, max_swaps: int = 2):
    """Return (bible, target, previous) with up to max_swaps names re-rendered consistently.

    Only entries whose zh is in the current chunk and whose en is in the target are eligible,
    so every swap is visible in the training signal.
    """
    rng = rng or random.Random()
    cur = "\n".join(current)
    tgt = "\n".join(target)
    eligible = [e for e in bible.names if e.zh in cur and re.search(rf"(?<![A-Za-z]){re.escape(e.en)}(?![A-Za-z])", tgt)]
    rng.shuffle(eligible)
    chosen = [e for e in eligible if rng.random() < p][:max_swaps]
    if not chosen:
        return bible, list(target), list(previous)
    names = list(bible.names)
    new_target, new_prev = list(target), list(previous)
    for e in chosen:
        new_en = rng.choice(_variants(e.en, rng))
        names[names.index(e)] = Entry(zh=e.zh, en=new_en, note=e.note)
        new_target = [_replace(t, e.en, new_en) for t in new_target]
        new_prev = [Pair(pp.zh, _replace(pp.en, e.en, new_en)) for pp in new_prev]
    return bible.model_copy(update={"names": names}), new_target, new_prev


def drop_entries(bible: Bible, rng: random.Random | None = None, p: float = 0.15) -> Bible:
    rng = rng or random.Random()
    keep = lambda xs: [x for x in xs if rng.random() >= p]
    style = bible.style.model_copy(update={"address": keep(bible.style.address)})
    return bible.model_copy(update={"names": keep(bible.names), "terms": keep(bible.terms), "style": style})
