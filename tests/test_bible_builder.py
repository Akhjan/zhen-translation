from bible_builder import capitalized_spans, merge_seed, norm_key, pinyin_forms, restore_case, word_ngrams
from prompt import Bible, Entry, Style


def test_capitalized_spans():
    s = capitalized_spans("Yang Rui's lab at Peking University. The Ministry of Education agreed.")
    assert {"Yang Rui", "Peking University", "Ministry of Education"} <= s
    assert "Rui's" not in s


def test_pinyin_forms_and_norm_key():
    assert pinyin_forms("胥岸青") == ("xuanqing", "Xu Anqing")
    assert norm_key("Xu An-qing") == norm_key("Xu Anqing") == "xuanqing"


def test_word_ngrams_drop_stopword_edges():
    g = word_ngrams("the job assignment of graduates")
    assert "job assignment" in g and "the job" not in g


def test_restore_case():
    assert restore_case("peking university", ["He went to Peking University.", "Peking University!"]) == "Peking University"
    assert restore_case("job assignment", ["a job assignment"]) == "job assignment"


def test_merge_seed_manual_wins_and_keeps_auto_variants():
    auto = Bible(names=[Entry(zh="胥岸青", en="Xu An Qing", variants=["Xu An-qing"]), Entry(zh="杨锐", en="Yang Rui")],
                 terms=[Entry(zh="包分配", en="guaranteed job placement")])
    seed = Bible(names=[Entry(zh="胥岸青", en="Xu Anqing", note="rival")],
                 terms=[Entry(zh="包分配", en="job assignment"), Entry(zh="团委", en="Youth League committee")],
                 style=Style(address=[Entry(zh="王姐", en="Sister Wang")]), summary="s")
    m = merge_seed(auto, seed)
    xu = m.names[0]
    assert (xu.en, xu.note, xu.variants) == ("Xu Anqing", "rival", ["Xu An Qing", "Xu An-qing"])
    assert [e.zh for e in m.names] == ["胥岸青", "杨锐"]
    assert [(e.zh, e.en) for e in m.terms] == [("包分配", "job assignment"), ("团委", "Youth League committee")]
    assert m.terms[0].variants == ["guaranteed job placement"] and m.summary == "s"
    assert m.style.address[0].en == "Sister Wang"
