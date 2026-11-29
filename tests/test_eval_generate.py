"""Tes eval_hf_generate: pure-Python (tanpa torch) + validasi berkas prompt proyek."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_hf_generate as g  # noqa: E402

PROMPTS = ROOT / "evals" / "gen_id_prompts_v0.jsonl"


def test_text_metrics_indonesian_vs_english():
    idm = g.text_metrics("Firewall adalah sistem yang dapat memblokir lalu lintas dari luar dan untuk melindungi jaringan")
    enm = g.text_metrics("The firewall is a system that can block traffic from outside and to protect the network")
    assert idm["id_stopword_share"] > 0.7 and enm["id_stopword_share"] < 0.3
    assert idm["cjk_ratio"] == 0.0


def test_text_metrics_cjk_and_repetition():
    m = g.text_metrics("keamanan 网络安全 很重要")
    assert 0.3 < m["cjk_ratio"] < 0.7
    rep = g.text_metrics("a b c " * 10)
    assert rep["distinct_3gram_ratio"] < 0.2
    assert g.text_metrics("satu dua tiga empat lima enam")["distinct_3gram_ratio"] == 1.0


def test_text_metrics_empty_and_short_are_none_not_crash():
    m = g.text_metrics("")
    assert m["chars"] == 0 and m["cjk_ratio"] is None and m["id_stopword_share"] is None
    assert m["distinct_3gram_ratio"] is None
    assert g.text_metrics("dua kata")["distinct_3gram_ratio"] is None


@pytest.mark.parametrize("x,want", [(None, set()), (2, {2}), ([1, 2], {1, 2}), ((3,), {3})])
def test_as_id_set(x, want):
    assert g.as_id_set(x) == want


def test_load_prompts_validation(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text('{"id":"a","prompt":"x"}\n{"id":"a","prompt":"y"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unik"):
        g.load_prompts(p)
    p.write_text('{"id":"a","prompt":"  "}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="kosong"):
        g.load_prompts(p)
    p.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="kosong"):
        g.load_prompts(p)
    p.write_text('{"id":"a","prompt":"x"}\n', encoding="utf-8")
    assert g.load_prompts(p)[0]["id"] == "a"


def test_main_refuses_overwrite_and_bad_length(tmp_path):
    out = tmp_path / "o.json"
    out.write_text("{}")
    base = ["--model-id", "m", "--prompts", str(PROMPTS)]
    with pytest.raises(SystemExit, match="sudah ada"):
        g.main(base + ["--out", str(out)])
    with pytest.raises(SystemExit, match="1..512"):
        g.main(base + ["--max-new-tokens", "0", "--out", str(tmp_path / "n.json")])
    assert out.read_text() == "{}"


def test_project_prompt_file():
    rows = g.load_prompts(PROMPTS)
    assert len(rows) == 20
    assert [r["id"] for r in rows] == [f"gen-{i:03d}" for i in range(1, 21)]
    assert len({r["prompt"] for r in rows}) == 20
    styles = [r["style"] for r in rows]
    assert styles.count("prefix") == 14 and styles.count("qa") == 6
    for r in rows:
        assert len(r["prompt"]) <= 200
        if r["style"] == "qa":
            assert r["prompt"].startswith("Pertanyaan:") and r["prompt"].endswith("\nJawaban:")
        else:
            assert not r["prompt"].rstrip().endswith((".", "?", ":", "!"))
        # pemeriksaan kasar: prompt tidak didominasi kata fungsi Inggris (istilah teknis Inggris
        # seperti "defense in depth" dibolehkan; heuristik tidak bermakna pada teks pendek)
        share = g.text_metrics(r["prompt"])["id_stopword_share"]
        assert share is None or share >= 0.5, r["id"]
