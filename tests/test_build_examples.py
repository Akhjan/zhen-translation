import random

from build_examples import apply_rewrites, chunk_chapter, same_name


def test_same_name():
    assert same_name("Xu An Qing", "Xu Anqing") and same_name("Wang Xiao-yun", "Wang Xiaoyun")
    assert same_name("Hokuto Kubo", "Kubo Hokuto") and same_name("Lu Chencai", "Lu Chengcai")
    assert not same_name("Annabelle", "Anna") and not same_name("Zhang Jingjing", "Zhang Liangliang")
    assert not same_name("Canadian", "Canada") and not same_name("Brits", "British")
    assert not same_name("Bai Lao", "Old Master Bai") and not same_name("Democrats", "Democratic Party")


def test_apply_rewrites_word_boundaries_longest_first():
    rw = {"Xu An Qing": "Xu Anqing", "HuaRui": "Huarui"}
    assert apply_rewrites("Xu An Qing met HuaRui staff; HuaRuis no.", rw) == "Xu Anqing met Huarui staff; HuaRuis no."


def _p(i, flag="ok"):
    return {"zh": f"段{i}" * 10, "en": f"P{i}", "flag": flag, "i": i}


def test_chunks_respect_flags_gaps_and_window():
    pairs = [_p(i) for i in range(10)] + [_p(10, "condensed")] + [_p(i) for i in range(12, 20)]
    out = chunk_chapter(pairs, random.Random(0), min_par=3, max_par=4)
    for win, chunk in out:
        idx = [int(p.en[1:]) for p in chunk]
        assert idx == list(range(idx[0], idx[0] + len(idx)))          # contiguous
        assert 10 not in idx and not (idx[0] < 11 < idx[-1])          # never across the flag/gap
        if win:
            w = [int(p.en[1:]) for p in win]
            assert w[-1] == idx[0] - 1 and len(w) <= 3                # window = immediately preceding
            assert (w[0] >= 12) == (idx[0] >= 12)                     # window resets after the gap
    assert sum(len(c) for _, c in out) == 18                          # every good paragraph used once
