import sqlite3

from novelflow_loader import (
    LEFTOVER_ZH,
    OK,
    PASSTHROUGH,
    TOO_SHORT,
    Chapter,
    align_chapter,
    assign_splits,
    flag_pair,
    load,
)

ZH = "第12章 测试   第12章 测试\n他来了。\n她走了。\n……\n求月票！感谢盟主打赏！\n(本章完)"
EN_DUP = "Chapter 12: Test\n\nChapter 12: Test\n\nHe came.\n\nShe left.\n\n……\n\nVotes please!\n\n*(End of this chapter)*"


def test_align_strips_titles_markers_and_author_notes():
    pairs, reason = align_chapter("第12章 测试", ZH, "Chapter 12: Test", EN_DUP)
    assert reason == "ok"
    assert [(p["zh"], p["en"]) for p in pairs] == [("他来了。", "He came."), ("她走了。", "She left."), ("……", "...")]
    assert [p["flag"] for p in pairs] == [OK, OK, PASSTHROUGH]


def test_site_number_prefix_in_title():
    pairs, _ = align_chapter("525.第525章 淘宝", "525.第525章 淘宝   第525章 淘宝\n正文。",
                             "525. Taobao", "525. Taobao\n\nBody.")
    assert pairs == [{"zh": "正文。", "en": "Body.", "flag": OK, "i": 0}]


def test_mismatch_and_missing_are_dropped():
    assert align_chapter("第1章 a", "第1章 a\n一。\n二。", "Chapter 1", "One.")[1] == "count_mismatch"
    assert align_chapter("第1章 a", "第1章 a\n一。", None, None)[1] == "no_english"
    assert align_chapter("第1章 a", "第1章 a\n一二三四五。", "Chapter 1", "一二三四五。")[1] == "mostly_untranslated"


def test_flags():
    assert flag_pair("……", "……") == PASSTHROUGH
    assert flag_pair("他来了。", "He came. 他来了") == LEFTOVER_ZH
    assert flag_pair("这是一个非常非常非常长的句子，用来测试译文太短的情况，必须超过二十五个汉字才行。", "Short.") == TOO_SHORT
    assert flag_pair("他来了。", "He came.") == OK


def _ch(novel, n):
    return Chapter(novel, "id", n, f"第{n}章", "", f"u{n}", [])


def test_splits_holdout_test_gap():
    chs = [_ch("A", i) for i in range(1, 101)] + [_ch("B", i) for i in range(1, 30)] + [_ch("H", i) for i in range(5)]
    assign_splits(chs, {"H"}, test_frac=0.05, min_test=10, gap=3)
    a = {c.chapter: c.split for c in chs if c.novel == "A"}
    assert all(a[i] == "test" for i in range(91, 101))
    assert all(a[i] == "gap" for i in range(88, 91))
    assert a[87] == "train"
    assert all(c.split == "train" for c in chs if c.novel == "B")     # too small for a test split
    assert all(c.split == "test_novel" for c in chs if c.novel == "H")


def test_load_never_modifies_source(tmp_path):
    db = tmp_path / "nf.db"
    con = sqlite3.connect(db)
    con.executescript("""
      create table novels (id text primary key, title text, original_title text);
      create table chapter_history (url text primary key, title text, text text, english_title text,
        english_text text, novel_id text, saved_at integer);
      insert into novels values ('n1', 'Novel One', null);
    """)
    con.execute("insert into chapter_history values (?,?,?,?,?,?,?)",
                ("u1", "第12章 测试", ZH, "Chapter 12: Test", EN_DUP, "n1", 0))
    con.commit()
    con.close()
    before = db.read_bytes()
    chapters, rep = load(db)
    assert db.read_bytes() == before
    assert len(chapters) == 1 and chapters[0].chapter == 12 and chapters[0].novel == "Novel One"
    assert rep.novels["Novel One"]["pairs_ok"] == 2


def test_mismatch_recovered_with_ratio():
    zh = "第1章 a\n" + "\n".join(f"第{i}段，这是一个相当长的中文段落，用于测试对齐。" for i in range(12))
    en = "\n\n".join(f"Paragraph {i}: this is a fairly long English paragraph used to test the alignment." for i in range(8))
    pairs, reason = align_chapter("第1章 a", zh, None, en, ratio=3.5)
    assert reason == "recovered"
    assert [p["i"] for p in pairs] == list(range(8))           # truncated tail dropped, prefix kept
    assert all(p["zh"].startswith(f"第{p['i']}段") for p in pairs)
