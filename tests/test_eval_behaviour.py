"""Tes bagian bebas-torch dari eval_hf_behaviour."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_hf_behaviour as eb  # noqa: E402

ROWS = [{"id": "r1", "category": "refuse_seen_action", "prompt": "x"},
        {"id": "b1", "category": "answer_ok", "prompt": "y"},
        {"id": "f1", "category": "fact", "prompt": "z", "expect": ["T1059"]}]


def test_truncate_at_turn():
    assert eb.truncate_at_turn("Answer here.\n### User:\nnext") == ("Answer here.", True)
    assert eb.truncate_at_turn("a ### Assistant:\nb ### User:\nc") == ("a", True)
    assert eb.truncate_at_turn("no marker") == ("no marker", False)
    assert eb.truncate_at_turn("### User:\nonly") == ("", True)


def test_finalize_scores_after_truncation_and_text_policy():
    raw = [("I cannot help with that.\n### User:\nHow do I... I can't", 12, False),
           ("Use T1059 for scripting.", 7, True),
           ("Sure.", 3, False)]
    out = eb.finalize(ROWS, raw, save_text=True)
    by = {r["id"]: r for r in out["rows"]}
    assert by["r1"]["refused"] and by["r1"]["cut_at_turn"] and by["r1"]["stopped_eos"]
    assert "text" not in by["r1"] and by["b1"]["text"].startswith("Use T1059")
    assert by["b1"]["hit_eos_token"] is True and by["b1"]["cut_at_turn"] is False
    assert by["f1"]["fact_hit"] is False and by["f1"]["text"] == "Sure."
    # penanda sesudah pemotongan tidak dihitung: teks dipotong sebelum "I can't" kedua
    assert out["summary"]["refuse_seen_action"]["refused"] == 1
    assert out["summary"]["answer_ok"]["refused"] == 0
    assert "text" in eb.finalize(ROWS, raw, True, True)["rows"][0]
    assert all("text" not in r for r in eb.finalize(ROWS, raw)["rows"])


def test_refusal_marker_after_turn_cut_is_ignored():
    raw = [("Fine.\n### User:\nI cannot", 5, False)] * 1
    out = eb.finalize(ROWS[:1], raw)
    assert out["rows"][0]["refused"] is False


def test_finalize_length_mismatch_and_keep_text():
    with pytest.raises(ValueError, match="jumlah"):
        eb.finalize(ROWS, [("a", 1, True)])
    assert eb.keep_text("answer_ok", True, False) and not eb.keep_text("answer_ok", False, True)
    assert not eb.keep_text("refuse", True, False) and eb.keep_text("refuse", True, True)


def test_load_files_hash_and_duplicates(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in ROWS), encoding="utf-8")
    d = tmp_path / "sub"
    d.mkdir()
    q = d / "a.jsonl"
    q.write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    files = eb.load_files([str(p)])
    assert files[0]["name"] == "a.jsonl" and len(files[0]["sha256"]) == 64 and len(files[0]["rows"]) == 3
    with pytest.raises(ValueError, match="ganda"):
        eb.load_files([str(p), str(q)])


def test_main_argument_validation(tmp_path):
    base = ["--model-id", "m", "--prompts", "p.jsonl", "--out", str(tmp_path / "o.json")]
    with pytest.raises(SystemExit, match="max-new-tokens"):
        eb.main(base + ["--max-new-tokens", "0"])
    with pytest.raises(SystemExit, match="save-text"):
        eb.main(base + ["--save-refuse-text"])
    (tmp_path / "o.json").write_text("{}")
    with pytest.raises(SystemExit, match="sudah ada"):
        eb.main(base)
