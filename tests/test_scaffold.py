import json

from config import REPO_ROOT, load_config


def test_config_loads():
    cfg = load_config()
    assert cfg["student"]["id"] == "tencent/Hy-MT3-1.8B"
    assert cfg["teacher"]["dtype"] == "float16"  # T4 has no bf16


def test_every_kernel_is_private_and_uses_t4():
    metas = list((REPO_ROOT / "kaggle").glob("*/kernel-metadata.json"))
    assert metas
    for p in metas:
        m = json.loads(p.read_text())
        assert m["is_private"] is True, p
        assert m["machine_shape"] == "NvidiaTeslaT4", p
        assert (p.parent / m["code_file"]).exists(), p


def test_novel_text_is_gitignored():
    gi = (REPO_ROOT / ".gitignore").read_text().splitlines()
    assert "data/" in gi and "samples/*.txt" in gi
