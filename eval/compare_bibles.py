"""Compare a bible built from Chinese only (bible_zh) with one built from parallel text (bible_builder).

    uv run python eval/compare_bibles.py data/bibles/rebirth_of_the_wild_era.draft.json \
        data/bibles_zh/rebirth_of_the_wild_era.draft.json

Recall: share of the reference's entries (most frequent first) that the zh-only bible has.
Agreement: of those found, share with the same English (ignoring case/spacing, or a listed variant).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bible_builder import norm_key
from prompt import Bible


def same(a, ref) -> bool:
    return norm_key(a.en) in {norm_key(ref.en), *(norm_key(v) for v in ref.variants)}


def compare(ref: Bible, zh: Bible, show: int = 0) -> dict:
    Z = {e.zh: e for e in zh.names + zh.terms + zh.style.address}
    out = {}
    for kind, G in (("names", ref.names), ("terms", ref.terms), ("address", ref.style.address)):
        for top in (30, 100):
            sub = G[:top]
            found = [e for e in sub if e.zh in Z]
            agree = [e for e in found if same(Z[e.zh], e)]
            out[f"{kind}@{top}"] = {"found": f"{len(found)}/{len(sub)}", "same_en": f"{len(agree)}/{len(found)}"}
        if show:
            out[f"{kind}/differ"] = [f"{e.zh}: ref={e.en!r} zh-only={Z[e.zh].en!r}" for e in G[:show]
                                     if e.zh in Z and not same(Z[e.zh], e)]
            out[f"{kind}/missing"] = [f"{e.zh}={e.en}" for e in G[:show] if e.zh not in Z]
    R = {e.zh for e in ref.names + ref.terms + ref.style.address}
    extra = [e for e in zh.names + zh.terms + zh.style.address if e.zh not in R]
    out["extra_entries"] = len(extra)
    if show:
        out["extra/sample"] = [f"{e.zh}={e.en}" for e in extra[:show]]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference", type=Path)
    ap.add_argument("zh_only", type=Path)
    ap.add_argument("--show", type=int, default=40)
    a = ap.parse_args()
    res = compare(Bible.model_validate_json(a.reference.read_text(encoding="utf-8")),
                  Bible.model_validate_json(a.zh_only.read_text(encoding="utf-8")), a.show)
    for k, v in res.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
