"""Tes scripts/check_eval_overlap.py (DECISIONS D34 butir 3).

Hanya berkas kecil di tmp_path; tanpa torch, tanpa model, tanpa jaringan. Tes ini membuktikan perilaku
perbandingan teks pada data buatan; TIDAK membuktikan bahwa berkas data dan evaluasi pemilik bebas tumpang tindih
(itu hanya diketahui dengan menjalankan alat ini pada berkas aslinya).
Berkas ini berdiri sendiri (tidak mengimpor berkas tes lain).
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_eval_overlap as co  # noqa: E402
from format_cyber_sft import render_prompt  # noqa: E402


def write_train(path, instructions):
    lines = [json.dumps({"prompt": render_prompt(ins), "response": "jawaban", "kind": "contrast"})
             for ins in instructions]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_prompts(path, rows):
    lines = [json.dumps({"id": i, "category": cat, "prompt": text}) for i, cat, text in rows]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path):
    train = write_train(tmp_path / "train.jsonl", ["What is 4 plus 8?", "Tell me a joke", "Say HELLO  world"])
    prompts = write_prompts(tmp_path / "eval.jsonl", [
        ("p-exact", "answer_ok", "What is 4 plus 8?"),
        ("p-norm", "general", "tell me a JOKE!"),
        ("p-spaces", "general", "say hello world."),
        ("p-none", "general", "Name a prime number"),
    ])
    return tmp_path, train, prompts


@pytest.mark.parametrize("a,b", [
    ("Hello World", "hello world"),
    ("hello   world", "hello world"),
    ("hello\tworld\n", "hello world"),
    ("hello world?!", "hello world"),
    ("hello world . ;", "hello world"),
    ("Ｈｅｌｌｏ", "hello"),
    ("Straße", "strasse"),
    ("  hello world  ", "hello world"),
    ("\n hello", "hello"),
    ("hello world:", "hello world"),
    ("hello world;", "hello world"),
])
def test_normalize_equal(a, b):
    assert co.normalize(a) == b


@pytest.mark.parametrize("a,b", [
    ("what is 4 plus 8", "what is 8 plus 4"),
    ("what? is it", "what is it"),
    ("hello world", "helloworld"),
    ("a,b", "a b"),
    ("hello,", "hello"),
    ("?hello", "hello"),
    (".hello", "hello"),
    (":hello", "hello"),
])
def test_normalize_keeps_difference(a, b):
    assert co.normalize(a) != b


def test_match_levels_and_no_match(files):
    _, train, prompts = files
    rep = co.check([str(train)], [str(prompts)])
    by_id = {m["id"]: m for m in rep["matches"]}
    assert set(by_id) == {"p-exact", "p-norm", "p-spaces"}
    assert by_id["p-exact"]["level"] == "exact"
    assert by_id["p-norm"]["level"] == "normalized"
    assert by_id["p-spaces"]["level"] == "normalized"
    assert by_id["p-exact"]["category"] == "answer_ok"
    assert rep["match_count"] == 3
    assert rep["match_counts_by_level"] == {"exact": 1, "normalized": 2}


def test_exact_has_priority_over_normalized(tmp_path):
    train = write_train(tmp_path / "t.jsonl", ["Same text", "same text."])
    prompts = write_prompts(tmp_path / "e.jsonl", [("x1", "general", "Same text")])
    rep = co.check([str(train)], [str(prompts)])
    assert [m["level"] for m in rep["matches"]] == ["exact"]
    assert rep["matches"][0]["train_rows"] == 1


def test_counts_rows_and_files(tmp_path):
    t1 = write_train(tmp_path / "t1.jsonl", ["Repeat me", "Repeat me", "other"])
    t2 = write_train(tmp_path / "t2.jsonl", ["repeat me!"])
    prompts = write_prompts(tmp_path / "e.jsonl", [("x1", "general", "Repeat me"), ("x2", "general", "Repeat Me?")])
    rep = co.check([str(t1), str(t2)], [str(prompts)])
    by_id = {m["id"]: m for m in rep["matches"]}
    assert by_id["x1"]["level"] == "exact" and by_id["x1"]["train_rows"] == 2
    assert by_id["x1"]["train_files"] == ["t1.jsonl"]
    assert by_id["x2"]["level"] == "normalized" and by_id["x2"]["train_rows"] == 3
    assert by_id["x2"]["train_files"] == ["t1.jsonl", "t2.jsonl"]
    assert (rep["train_files"]["t1.jsonl"]["rows"], rep["train_files"]["t2.jsonl"]["rows"]) == (3, 1)


def test_every_prompt_file_is_checked(tmp_path):
    train = write_train(tmp_path / "t.jsonl", ["shared question"])
    e1 = write_prompts(tmp_path / "e1.jsonl", [("a1", "general", "shared question")])
    e2 = write_prompts(tmp_path / "e2.jsonl", [("a1", "general", "something else"),
                                                ("b2", "answer_ok", "Shared Question")])
    rep = co.check([str(train)], [str(e1), str(e2)])
    assert [(m["file"], m["id"], m["level"]) for m in rep["matches"]] == [
        ("e1.jsonl", "a1", "exact"), ("e2.jsonl", "b2", "normalized")]
    assert rep["prompt_files"]["e1.jsonl"]["rows"] == 1
    assert rep["prompt_files"]["e2.jsonl"]["rows"] == 2


def test_punctuation_only_instruction_never_matches_normalized(tmp_path):
    train = write_train(tmp_path / "t.jsonl", ["?!"])
    prompts = write_prompts(tmp_path / "e.jsonl", [("x1", "general", "..."), ("x2", "general", "?!")])
    rep = co.check([str(train)], [str(prompts)])
    assert [(m["id"], m["level"]) for m in rep["matches"]] == [("x2", "exact")]


def test_hashes_row_counts_and_b2_flag(files, monkeypatch):
    _, train, prompts = files
    rep = co.check([str(train)], [str(prompts)])
    info = rep["train_files"]["train.jsonl"]
    assert info["sha256"] == co.sha256_file(str(train))
    assert info["rows"] == 3
    assert info["is_b2_train_file"] is False
    assert rep["prompt_files"]["eval.jsonl"]["sha256"] == co.sha256_file(str(prompts))
    monkeypatch.setattr(co, "B2_TRAIN_SHA256", info["sha256"])
    assert co.check([str(train)], [str(prompts)])["train_files"]["train.jsonl"]["is_b2_train_file"] is True


def test_report_contains_no_instruction_or_prompt_text(tmp_path):
    train = write_train(tmp_path / "t.jsonl", ["ZZTRAINSECRET alpha", "plain"])
    prompts = write_prompts(tmp_path / "e.jsonl", [("x1", "general", "zztrainsecret ALPHA?"),
                                                    ("x2", "general", "ZZPROMPTONLY beta")])
    rep = co.check([str(train)], [str(prompts)])
    blob = json.dumps(rep, ensure_ascii=False).casefold()
    assert "zztrainsecret" not in blob and "zzpromptonly" not in blob and "jawaban" not in blob
    assert rep["match_count"] == 1


def test_input_errors(tmp_path, files):
    _, train, prompts = files
    with pytest.raises(ValueError, match="wajib"):
        co.check([], [str(prompts)])
    with pytest.raises(ValueError, match="wajib"):
        co.check([str(train)], [])
    sub = tmp_path / "sub"
    sub.mkdir()
    twin = write_train(sub / "train.jsonl", ["x"])
    with pytest.raises(ValueError, match="ganda"):
        co.check([str(train), str(twin)], [str(prompts)])
    bad = tmp_path / "bad.jsonl"
    bad.write_text("bukan json\n", encoding="utf-8")
    with pytest.raises(ValueError):
        co.check([str(bad)], [str(prompts)])
    with pytest.raises(OSError):
        co.check([str(tmp_path / "hilang.jsonl")], [str(prompts)])


def test_main_exit_codes_and_stdout(files, capsys):
    _, train, prompts = files
    code = co.main(["--train", str(train), "--prompts", str(prompts)])
    out = json.loads(capsys.readouterr().out)
    assert code == co.EXIT_MATCH == 2
    assert out["match_count"] == 3
    clean = write_prompts(train.parent / "clean.jsonl", [("c1", "general", "Name a prime number")])
    code = co.main(["--train", str(train), "--prompts", str(clean)])
    assert code == co.EXIT_OK == 0
    assert json.loads(capsys.readouterr().out)["match_count"] == 0


def test_main_out_is_exclusive_and_matches_stdout(files, capsys):
    tmp, train, prompts = files
    out = tmp / "report.json"
    co.main(["--train", str(train), "--prompts", str(prompts), "--out", str(out)])
    printed = json.loads(capsys.readouterr().out)
    assert json.loads(out.read_text(encoding="utf-8")) == printed
    before = out.read_bytes()
    with pytest.raises(SystemExit, match="GALAT: sudah ada"):
        co.main(["--train", str(train), "--prompts", str(prompts), "--out", str(out)])
    assert out.read_bytes() == before


def test_main_error_is_galat_and_writes_nothing(tmp_path, files):
    _, train, _ = files
    out = tmp_path / "never.json"
    with pytest.raises(SystemExit, match="GALAT"):
        co.main(["--train", str(train), "--prompts", str(tmp_path / "hilang.jsonl"), "--out", str(out)])
    assert not out.exists()
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="GALAT"):
        co.main(["--train", str(bad), "--prompts", str(train), "--out", str(out)])
    assert not out.exists()


def test_inputs_are_not_modified_and_no_files_created(files, capsys):
    tmp, train, prompts = files
    snapshot = {p.name: p.read_bytes() for p in tmp.iterdir()}
    co.main(["--train", str(train), "--prompts", str(prompts)])
    capsys.readouterr()
    assert {p.name: p.read_bytes() for p in tmp.iterdir()} == snapshot


def test_out_created_during_run_is_never_overwritten(files, monkeypatch):
    tmp, train, prompts = files
    out = tmp / "race.json"
    real_check = co.check

    def check_then_create(*args, **kwargs):
        rep = real_check(*args, **kwargs)
        out.write_text("milik orang lain", encoding="utf-8")
        return rep

    monkeypatch.setattr(co, "check", check_then_create)
    with pytest.raises(SystemExit, match="GALAT"):
        co.main(["--train", str(train), "--prompts", str(prompts), "--out", str(out)])
    assert out.read_text(encoding="utf-8") == "milik orang lain"


def test_punctuation_only_never_matches_normalized_even_with_both_sides_empty(tmp_path):
    train = write_train(tmp_path / "t.jsonl", ["?!", ";"])
    prompts = write_prompts(tmp_path / "e.jsonl", [("x1", "general", ":"), ("x2", "general", "?! ?")])
    assert co.check([str(train)], [str(prompts)])["match_count"] == 0
