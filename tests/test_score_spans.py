import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from score_spans import auto_check, score

IDIOM = {"id": "x", "category": "idiom", "source": "", "span": "", "expected_handling": "",
         "accept": ["wet behind the ears", "beard"], "reject": ["teeth"]}


def test_auto_check():
    assert auto_check(IDIOM, "He's still wet behind the ears.") == "pass"
    assert auto_check(IDIOM, "He has no teeth, no beard.") == "fail"          # reject wins
    assert auto_check(IDIOM, None) == "fail"
    assert auto_check({**IDIOM, "accept": []}, "anything") == "judge"


def test_score_aggregates_by_category():
    r = score([IDIOM, {**IDIOM, "id": "y", "category": "slang"}], ["a beard", "nothing"])
    assert r["pass_rate"] == 0.5 and r["by_category"] == {"idiom": "1/1", "slang": "0/1"}
