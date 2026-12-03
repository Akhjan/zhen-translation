from bible_builder import Candidate
from bible_zh import collapse, contexts, decide, fragments, normalize


def C(zh, kind="name", pos="nr", count=10, ids=None):
    return Candidate(zh, kind, count, ids or [], pos)


def test_person_names_use_pinyin_over_model_guesses():
    en, conf, _, _ = decide(C("樊馨曼"), ["Fan Ximian", "Fan Ximian", "Fan Xinman"])
    assert (en, conf) == ("Fan Xinman", "high")
    en, conf, _, _ = decide(C("牟其中", pos="surname_ngram"), ["Mou Zhong", "Mou Zhong", "Mou Zhong"])
    assert en == "Mou Qizhong"                     # same surname + word count -> mis-heard pinyin
    en, _, _, _ = decide(C("安娜"), ["Anna", "Anna", "Anna"])
    assert en == "Anna"                            # a foreign name keeps the model's rendering


def test_ordinary_words_are_not_names():
    assert decide(C("时间", pos="surname_ngram"), ["Time", "Time", "Time"])[1] == "rejected"
    assert decide(C("张开", pos="surname_ngram"), ["open", "open", "open"])[1] == "rejected"


def test_address_with_title_and_period():
    en, conf, _, _ = decide(C("宋老板", kind="address", pos="address"), ["Mr. Song", "Mr. Song", "Boss Song"])
    assert (en, conf) == ("Mr. Song", "high")


def test_context_translation_collapses_to_the_term():
    assert collapse(["Lu Huizhen finally smiled", "Lu Huizhen", "Lu Huizhen said"], 4) == ["Lu Huizhen"] * 3


def test_term_normalization():
    assert normalize(C("股份制", kind="term", pos="n"), "The Shareholding system") == "shareholding system"
    assert normalize(C("教育局", kind="term", pos="n"), "The Education Bureau") == "Education Bureau"
    assert normalize(C("五角场", kind="term", pos="n"), "Wujiaochang") == "Wujiaochang"


def test_fragments():
    paras = ["他去了时光咖啡。", "时光咖啡很好。", "在时光咖啡见。", "时光咖啡店里。", "时光咖啡吧。",
             "陈桃的书。", "和陈说。"]
    cands = [C("时光咖", kind="term", pos="n", ids=[0, 1, 2, 3, 4]), C("陈桃的", ids=[5]), C("和陈", ids=[6]),
             C("宋老板", kind="address", pos="address", ids=[])]
    assert fragments(cands, paras) == {"时光咖", "陈桃的", "和陈"}


def test_contexts_pick_the_sentence():
    paras = ["前面的话。宋维扬起身道：“走了。”后面的话。"]
    assert contexts("宋维扬", paras, [0]) == ["宋维扬起身道：“走了。”"]
