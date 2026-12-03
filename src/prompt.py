"""Series bible schema, renderer, relevant-entry selector and prompt builder.

One template is used everywhere: teacher generation, training targets and phone inference.

Layout of the single user message (wrapped by the student's own chat template):

    【背景信息】            <- only bible entries whose zh appears in window + current chunk, plus summary
    ...
    【上文】                <- previous 1-3 source/translation pairs (token-capped), oldest first
    原文：... / 译文：...
    <instruction>
    【待翻译文本】
    ⟦1⟧ paragraph
    ⟦2⟧ paragraph

Target (assistant turn):

    ⟦1⟧ translation
    ⟦2⟧ translation
    [TL note: ...]          <- optional, zero or more lines at the end

The instruction wording follows Hy-MT's own background/context prompts (Chinese instruction,
no system prompt), extended with paragraph markers so a multi-paragraph chunk stays aligned.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field

# ---------------------------------------------------------------- schema


class Entry(BaseModel):
    zh: str = Field(min_length=1)
    en: str = Field(min_length=1)
    note: str = ""
    variants: list[str] = Field(default_factory=list)   # other renderings seen in data; never rendered,
                                                        # used to normalize training targets to `en`


class Style(BaseModel):
    keep_pinyin_names: bool = True
    address: list[Entry] = Field(default_factory=list)   # 王姐 -> Sister Wang, 小胥 -> Little Xu
    notes: list[str] = Field(default_factory=list)       # free-form style rules, always rendered
    tl_notes_allowed: bool = True


class Bible(BaseModel):
    title_zh: str = ""
    title_en: str = ""
    names: list[Entry] = Field(default_factory=list)
    terms: list[Entry] = Field(default_factory=list)
    style: Style = Field(default_factory=Style)
    summary: str = ""                                     # 2-4 sentences: who's who / current arc


# ---------------------------------------------------------------- tokens

_CJK = re.compile(r"[㐀-鿿豈-﫿　-〿＀-￯]")
_WORD = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9㐀-鿿豈-﫿　-〿＀-￯]")

TokenCounter = Callable[[str], int]


def approx_tokens(text: str) -> int:
    """Cheap, tokenizer-free estimate (~1 token per CJK char, ~1.3 per English word).

    Good enough for budgeting; pass a real `count_tokens` (e.g. from the student tokenizer) for exact caps.
    """
    return len(_CJK.findall(text)) + int(1.3 * len(_WORD.findall(text)))


def tokenizer_counter(tokenizer) -> TokenCounter:
    return lambda s: len(tokenizer(s, add_special_tokens=False)["input_ids"])


# ---------------------------------------------------------------- selection


@dataclass(frozen=True)
class Selected:
    names: list[Entry]
    terms: list[Entry]
    address: list[Entry]


def _hits(entries: Sequence[Entry], text: str) -> list[Entry]:
    return [e for e in entries if e.zh in text]


def select_relevant(bible: Bible, current: str, window: str = "") -> Selected:
    """Entries whose zh string appears in the current chunk or the window, current-chunk hits first.

    Within each group, entries keep bible order (the bible author's priority).
    """
    def pick(entries: Sequence[Entry]) -> list[Entry]:
        cur = _hits(entries, current)
        win = [e for e in _hits(entries, window) if e not in cur]
        return cur + win

    return Selected(pick(bible.names), pick(bible.terms), pick(bible.style.address))


# ---------------------------------------------------------------- rendering


def _line(e: Entry) -> str:
    return f"{e.zh} = {e.en}" + (f" ({e.note})" if e.note else "")


def render_bible(bible: Bible, sel: Selected, max_tokens: int = 600,
                 count_tokens: TokenCounter = approx_tokens) -> str:
    """Render summary + selected entries + style rules, dropping lowest-priority entries past the budget.

    When over budget, entries are removed from the tail of the longest of terms/address first (tails
    hold window-only hits), and names only after those are empty: names matter most for consistency.
    """
    names, terms, address = list(sel.names), list(sel.terms), list(sel.address)

    def build() -> str:
        parts: list[str] = []
        if bible.summary:
            parts.append(f"Story so far: {bible.summary}")
        if names:
            parts.append("Names:\n" + "\n".join(_line(e) for e in names))
        if terms:
            parts.append("Terms:\n" + "\n".join(_line(e) for e in terms))
        if address:
            parts.append("Forms of address:\n" + "\n".join(_line(e) for e in address))
        rules = []
        if bible.style.keep_pinyin_names:
            rules.append("Keep Chinese names in pinyin.")
        rules += bible.style.notes
        if rules:
            parts.append("Style: " + " ".join(rules))
        return "\n".join(parts)

    text = build()
    while count_tokens(text) > max_tokens and (terms or address or names):
        # trim the longest list from its tail (tail = window-only hits), terms/address before names
        victim = max((lst for lst in (terms, address) if lst), key=len, default=None) or names
        victim.pop()
        text = build()
    return text


# ---------------------------------------------------------------- prompt


@dataclass(frozen=True)
class Pair:
    zh: str
    en: str


INSTRUCTION = (
    "请结合背景信息和上文，将【待翻译文本】翻译为English。人名、术语和称呼必须与背景信息保持一致。"
    "按原文的段落编号⟦n⟧逐段输出译文，注意只需要输出翻译后的结果，不要额外解释，也不要翻译上文。"
)
INSTRUCTION_TL = "如遇成语、双关或时代用语，可在译文最后另起一行添加 [TL note: ...]。"
MARK = "⟦{}⟧"
_MARK_RE = re.compile(r"⟦(\d+)⟧")


def select_window(previous: Sequence[Pair], max_pairs: int = 3, max_tokens: int = 1500,
                  count_tokens: TokenCounter = approx_tokens) -> list[Pair]:
    """Most recent pairs (up to max_pairs) that fit the token cap; returned oldest-first."""
    out: list[Pair] = []
    used = 0
    for p in reversed(previous[-max_pairs:] if max_pairs else []):
        cost = count_tokens(p.zh) + count_tokens(p.en) + 4
        if used + cost > max_tokens:
            break
        out.append(p)
        used += cost
    return out[::-1]


def number(paragraphs: Sequence[str]) -> str:
    return "\n".join(f"{MARK.format(i)} {p}" for i, p in enumerate(paragraphs, 1))


def build_user_prompt(bible: Bible | None, current: Sequence[str], previous: Sequence[Pair] = (),
                      *, window_pairs: int = 3, window_tokens: int = 1500, bible_tokens: int = 600,
                      allow_tl_notes: bool | None = None,
                      count_tokens: TokenCounter = approx_tokens) -> str:
    if not current:
        raise ValueError("current chunk is empty")
    window = select_window(previous, window_pairs, window_tokens, count_tokens)
    cur_text = "\n".join(current)
    sections: list[str] = []
    if bible is not None:
        sel = select_relevant(bible, cur_text, "\n".join(p.zh for p in window))
        rendered = render_bible(bible, sel, bible_tokens, count_tokens)
        if rendered:
            sections.append("【背景信息】\n" + rendered)
    if window:
        sections.append("【上文】\n" + "\n".join(f"原文：{p.zh}\n译文：{p.en}" for p in window))
    tl = allow_tl_notes if allow_tl_notes is not None else (bible.style.tl_notes_allowed if bible else False)
    sections.append(INSTRUCTION + (INSTRUCTION_TL if tl else ""))
    sections.append("【待翻译文本】\n" + number(current))
    return "\n\n".join(sections)


def build_target(translations: Sequence[str], tl_notes: Sequence[str] = ()) -> str:
    body = number(translations)
    notes = "\n".join(f"[TL note: {n}]" for n in tl_notes)
    return body + ("\n" + notes if notes else "")


def build_messages(bible: Bible | None, current: Sequence[str], previous: Sequence[Pair] = (),
                   target: Sequence[str] | None = None, tl_notes: Sequence[str] = (), **kw) -> list[dict]:
    """Chat messages: one user turn (+ assistant turn when a target is given, for training)."""
    msgs = [{"role": "user", "content": build_user_prompt(bible, current, previous, **kw)}]
    if target is not None:
        if len(target) != len(current):
            raise ValueError(f"target has {len(target)} paragraphs, source has {len(current)}")
        msgs.append({"role": "assistant", "content": build_target(target, tl_notes)})
    return msgs


def render_chat(tokenizer, messages: list[dict], add_generation_prompt: bool | None = None) -> str:
    """Apply the student's own chat template (same call for training, teacher and phone)."""
    if add_generation_prompt is None:
        add_generation_prompt = messages[-1]["role"] == "user"
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


# ---------------------------------------------------------------- parsing


@dataclass
class Parsed:
    paragraphs: list[str | None]   # index i -> translation of ⟦i+1⟧, None if missing
    tl_notes: list[str]

    @property
    def complete(self) -> bool:
        return all(p for p in self.paragraphs)


_TL_RE = re.compile(r"^\s*\[TL note:\s*(.*?)\]\s*$", re.MULTILINE)
# lenient on output: models sometimes close a marker with the wrong bracket (⟦3⟦) or add spaces (⟦ 3 ⟧)
_OUT_MARK_RE = re.compile(r"⟦\s*(\d+)\s*[⟧⟦]")


def parse_output(text: str, n: int) -> Parsed:
    """Split a model reply back into n paragraphs by marker; collect trailing TL notes."""
    notes = _TL_RE.findall(text)
    body = _TL_RE.sub("", text)
    out: list[str | None] = [None] * n
    pieces = _OUT_MARK_RE.split(body)
    # pieces = [pre, idx1, text1, idx2, text2, ...]
    for idx, chunk in zip(pieces[1::2], pieces[2::2]):
        i = int(idx) - 1
        if 0 <= i < n and out[i] is None and chunk.strip():
            out[i] = chunk.strip()
    if n == 1 and out[0] is None and body.strip() and not _OUT_MARK_RE.search(body):
        out[0] = body.strip()   # tolerate a bare single-paragraph answer
    return Parsed(out, notes)
