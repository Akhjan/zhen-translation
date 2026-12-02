from cleaning import duplicate_keys, looks_omitted, looks_truncated, normalize_en, realign, sentence_counts


def test_normalize_en_house_style():
    assert normalize_en("“Hi,” she said… ‘really’——**no**") == "\"Hi,\" she said... 'really'—no"
    assert normalize_en("He read *Science*.") == "He read *Science*."
    assert normalize_en("Wait.... what -- now") == "Wait... what — now"
    assert normalize_en("Yes ， fine。") == "Yes, fine."


def test_sentence_counts_ignore_abbreviations():
    assert sentence_counts("他来了。她走了！", "Mr. Li came. She left!") == (2, 2)


def test_looks_omitted():
    zh = "他来了。她走了。天黑了。下雨了。风停了。"
    assert looks_omitted(zh, "He came.")
    assert not looks_omitted(zh, "He came. She left. It got dark. It rained. The wind stopped.")
    long_zh = "这是" * 30
    assert looks_omitted(long_zh, "Short.", novel_ratio=4.5)
    assert not looks_omitted(long_zh, "x" * 250, novel_ratio=4.5)


def test_duplicate_keys_caps_repeats():
    assert duplicate_keys(["……", "a", "……", "……", "… …"], cap=2) == {3, 4}


def _para(i, n):
    return f"P{i} " + "word " * n


def test_realign_identity_and_deletion():
    zh = ["字" * (10 + 7 * (i % 5)) for i in range(10)]
    en = [_para(i, 2 * (10 + 7 * (i % 5)) // 3) for i in range(10)]   # ~4 en chars per zh char
    assert realign(zh, en, ratio=4.0) == [(i, i) for i in range(10)]
    en_del = en[:4] + en[5:]
    got = dict(realign(zh, en_del, ratio=4.0))
    assert 4 not in got and all(got[i] == (i if i < 4 else i - 1) for i in got)


def test_looks_truncated():
    assert looks_truncated("他来了。", "As a result, Zhang Tudai almost became the")
    assert not looks_truncated("他来了。", 'He said, "Fine."')
    assert not looks_truncated("他说：", "He said:")
