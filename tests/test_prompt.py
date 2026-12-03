import random

import pytest
from pydantic import ValidationError

from augment import drop_entries, swap_names
from prompt import (
    Bible,
    Entry,
    Pair,
    Style,
    approx_tokens,
    build_messages,
    build_target,
    build_user_prompt,
    parse_output,
    render_bible,
    select_relevant,
    select_window,
)

BIBLE = Bible(
    names=[Entry(zh="胥岸青", en="Xu Anqing", note="Yang Rui's former PKU rival"),
           Entry(zh="杨锐", en="Yang Rui"), Entry(zh="王国华", en="Wang Guohua")],
    terms=[Entry(zh="包分配", en="job assignment"), Entry(zh="直升机干部", en="helicopter cadre"),
           Entry(zh="团委", en="Youth League committee")],
    style=Style(address=[Entry(zh="王姐", en="Sister Wang"), Entry(zh="小胥", en="Little Xu")],
                notes=["TL notes allowed for idioms."]),
    summary="Yang Rui is a scientist; Xu Anqing interns at the municipal committee.",
)


def test_schema_rejects_empty():
    with pytest.raises(ValidationError):
        Entry(zh="", en="x")


def test_bible_json_roundtrip():
    assert Bible.model_validate_json(BIBLE.model_dump_json()) == BIBLE


def test_select_only_present_entries_current_first():
    sel = select_relevant(BIBLE, current="小胥说，团委的事包分配。", window="胥岸青去了。杨锐笑了。")
    assert [e.zh for e in sel.names] == ["胥岸青", "杨锐"]          # window hits only, bible order
    assert [e.zh for e in sel.terms] == ["包分配", "团委"]
    assert [e.zh for e in sel.address] == ["小胥"]


def test_current_hits_precede_window_hits():
    sel = select_relevant(BIBLE, current="杨锐来了。", window="胥岸青去了。")
    assert [e.zh for e in sel.names] == ["杨锐", "胥岸青"]


def test_render_contains_summary_and_lines():
    sel = select_relevant(BIBLE, current="胥岸青和王姐", window="")
    out = render_bible(BIBLE, sel)
    assert "Story so far:" in out and "胥岸青 = Xu Anqing (Yang Rui's former PKU rival)" in out
    assert "王姐 = Sister Wang" in out and "Keep Chinese names in pinyin." in out
    assert "包分配" not in out


def test_render_respects_budget_and_drops_names_last():
    sel = select_relevant(BIBLE, current="胥岸青 杨锐 王国华 包分配 直升机干部 团委 王姐 小胥")
    full = render_bible(BIBLE, sel, max_tokens=10_000)
    small = render_bible(BIBLE, sel, max_tokens=approx_tokens(full) - 15)
    assert approx_tokens(small) <= approx_tokens(full) - 15
    assert "胥岸青 = Xu Anqing" in small            # names survive trimming
    assert small.count("\n") < full.count("\n")


def test_window_keeps_most_recent_within_cap():
    prev = [Pair(f"第{i}段", f"para {i}") for i in range(6)]
    assert [p.en for p in select_window(prev, 3)] == ["para 3", "para 4", "para 5"]
    one = select_window(prev, 3, max_tokens=approx_tokens("第5段") + approx_tokens("para 5") + 4)
    assert [p.en for p in one] == ["para 5"]
    assert select_window(prev, 0) == []


def test_prompt_layout_order():
    prev = [Pair("胥岸青来了。", "Xu Anqing arrived.")]
    s = build_user_prompt(BIBLE, ["小胥，早！", "王姐笑道。"], prev)
    i_bg, i_ctx, i_cur = s.index("【背景信息】"), s.index("【上文】"), s.index("【待翻译文本】")
    assert i_bg < i_ctx < i_cur
    assert "⟦1⟧ 小胥，早！\n⟦2⟧ 王姐笑道。" in s
    assert "原文：胥岸青来了。\n译文：Xu Anqing arrived." in s
    assert "TL note" in s                              # bible allows TL notes


def test_prompt_without_bible_or_window():
    s = build_user_prompt(None, ["你好"])
    assert "【背景信息】" not in s and "【上文】" not in s and "TL note" not in s


def test_messages_and_target_alignment():
    msgs = build_messages(BIBLE, ["a", "b"], target=["A", "B"], tl_notes=["x"])
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["content"] == "⟦1⟧ A\n⟦2⟧ B\n[TL note: x]"
    with pytest.raises(ValueError):
        build_messages(BIBLE, ["a", "b"], target=["A"])


def test_parse_roundtrip_and_missing():
    p = parse_output(build_target(["One.", "Two."], ["idiom"]), 2)
    assert p.paragraphs == ["One.", "Two."] and p.tl_notes == ["idiom"] and p.complete
    q = parse_output("⟦1⟧ One.\n⟦3⟧ junk", 2)
    assert q.paragraphs == ["One.", None] and not q.complete
    assert parse_output("Just text.", 1).paragraphs == ["Just text."]


def test_swap_names_is_consistent_everywhere():
    rng = random.Random(0)
    b, tgt, prev = swap_names(BIBLE, ["胥岸青来了。"], ["Xu Anqing came."],
                              [Pair("胥岸青", "Xu Anqing left.")], rng=rng, p=1.0)
    new = next(e.en for e in b.names if e.zh == "胥岸青")
    assert new != "Xu Anqing"
    assert tgt == [f"{new} came."] and prev[0].en == f"{new} left."
    assert BIBLE.names[0].en == "Xu Anqing"            # original untouched


def test_swap_skips_names_absent_from_target():
    b, tgt, _ = swap_names(BIBLE, ["胥岸青来了。"], ["He came."], rng=random.Random(0), p=1.0)
    assert b == BIBLE and tgt == ["He came."]


def test_drop_entries_bounds():
    assert drop_entries(BIBLE, random.Random(0), p=0.0) == BIBLE
    empty = drop_entries(BIBLE, random.Random(0), p=1.0)
    assert not empty.names and not empty.terms and not empty.style.address and empty.summary


def test_parse_output_tolerates_malformed_markers():
    p = parse_output("⟦1⟧ One.\n⟦2⟦ Two.\n⟦ 3 ⟧ Three.", 3)
    assert p.paragraphs == ["One.", "Two.", "Three."] and p.complete
