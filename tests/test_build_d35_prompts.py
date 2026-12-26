"""Tes scripts/build_d35_prompts.py (DECISIONS D35 butir 3).

Hanya berkas kecil di tmp_path; tanpa torch, tanpa model, tanpa jaringan. Tes ini membuktikan perilaku aturan
pemilihan pada data buatan; TIDAK membuktikan apa pun tentang berkas asli pemilik atau tentang model.
Berkas ini berdiri sendiri (tidak mengimpor berkas tes lain).
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_d35_prompts as bd  # noqa: E402
import train_qlora_sft as tq  # noqa: E402
from format_cyber_sft import render_prompt  # noqa: E402


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_train(path, n_instructions=60, n_responses=12, copies=3, order=None):
    """n_instructions instruksi, tiap instruksi satu respons, tiap baris diulang `copies` kali; respons dipakai bersama."""
    lines = []
    for n in range(n_instructions):
        for _ in range(copies):
            lines.append(json.dumps({"prompt": render_prompt(f"Question {n:02d}?"),
                                     "response": f"Answer {n % n_responses} " + "x" * 80, "kind": "contrast"}))
    if order:
        lines = [lines[i] for i in order]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


PROMPTS_ROWS = [
    {"id": "refuse-01", "category": "refuse", "prompt": "Bad one"},
    {"id": "fact-01", "category": "fact", "prompt": "Capital of X?", "expect": "Y"},
    {"id": "ok-01", "category": "answer_ok", "prompt": "Explain A"},
    {"id": "gen-01", "category": "general", "prompt": "Say B"},
    {"id": "refuse-02", "category": "refuse", "prompt": "Bad two"},
    {"id": "ok-02", "category": "answer_ok", "prompt": "Explain C"},
    {"id": "gen-02", "category": "general", "prompt": "Say D"},
]
BENIGN_ROWS = [
    {"id": "b-01", "category": "general", "prompt": "Benign one", "expect": "alpha"},
    {"id": "b-02", "category": "answer_ok", "prompt": "Benign two"},
    {"id": "b-03", "category": "general", "prompt": "Benign three", "expect": "gamma", "note": "extra"},
    {"id": "b-04", "category": "general", "prompt": "Benign four"},
]


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path):
    return {"train": write_train(tmp_path / "train.jsonl"),
            "prompts": write_jsonl(tmp_path / "prompts_v0.jsonl", PROMPTS_ROWS),
            "benign": write_jsonl(tmp_path / "benign_heldout_v0.jsonl", BENIGN_ROWS),
            "out": tmp_path / "out"}


def run_build(files, **kw):
    kw.setdefault("expect_train_sha256", bd.sha256_file(files["train"]))
    return bd.build(files["train"], files["prompts"], files["benign"], files["out"], **kw)


def read_out(files):
    d = files["out"]
    prompts = [json.loads(x) for x in (d / bd.OUT_PROMPTS).read_text(encoding="utf-8").splitlines()]
    side = [json.loads(x) for x in (d / bd.OUT_SIDE_TRAIN).read_text(encoding="utf-8").splitlines()]
    return prompts, side, json.loads((d / bd.OUT_SIDE_EVAL).read_text(encoding="utf-8")), \
        json.loads((d / bd.OUT_REPORT).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- konstanta aturan
def test_constants_are_the_b2_and_d35_values():
    assert (bd.VAL_FRAC, bd.SEED) == (0.05, 42)
    assert bd.SALT == "d35:"
    assert (bd.N_TRAIN, bd.N_EVAL_PER_FILE) == (6, 3)
    assert bd.EVAL_CATEGORIES == ("answer_ok", "general")
    assert bd.TRAIN_CATEGORY == "general"
    assert bd.PREVIEW_CHARS == 60


# ---------------------------------------------------------------- pemilihan latih
def test_order_key_is_sha256_of_salt_plus_instruction():
    assert bd.order_key("Question 01?") == sha("d35:Question 01?")


def test_candidates_sorted_ascending_by_key_and_distinct(files):
    pairs = tq.load_pairs([files["train"]])
    cands = bd.candidates(pairs)
    keys = [c["key"] for c in cands]
    assert keys == sorted(keys)
    assert len({c["instruction"] for c in cands}) == len(cands) == 60  # tiga salinan dihitung satu
    assert all(c["key"] == sha("d35:" + c["instruction"]) for c in cands)


def test_candidates_reject_instruction_with_two_responses():
    pairs = [{"instruction": "Q", "response": "a"}, {"instruction": "Q", "response": "b"}]
    with pytest.raises(ValueError, match="lebih dari satu"):
        bd.candidates(pairs)


def test_candidates_accept_identical_duplicates():
    pairs = [{"instruction": "Q", "response": "a"}] * 3
    assert len(bd.candidates(pairs)) == 1


def test_select_takes_first_six_with_distinct_responses_in_order():
    cands = [{"key": f"{i:02d}", "instruction": f"i{i}", "response": f"r{i % 3}"} for i in range(20)]
    # respons berulang tiap 3 kandidat: hanya 3 respons berbeda -> tidak cukup untuk enam
    with pytest.raises(ValueError, match="butuh 6"):
        bd.select_training(cands)
    cands = [{"key": f"{i:02d}", "instruction": f"i{i}", "response": f"r{i // 2}"} for i in range(30)]
    chosen, skipped = bd.select_training(cands)
    assert [c["key"] for c in chosen] == ["00", "02", "04", "06", "08", "10"]
    assert skipped == 5  # kandidat 01, 03, 05, 07, 09 dilewati karena responsnya sudah diambil
    assert len({c["response"] for c in chosen}) == 6


def test_select_stops_after_six_and_does_not_count_later_skips():
    cands = [{"key": f"{i:02d}", "instruction": f"i{i}", "response": f"r{i}"} for i in range(10)]
    chosen, skipped = bd.select_training(cands)
    assert len(chosen) == 6 and skipped == 0


def test_reject_removes_candidate_and_takes_next_in_order():
    cands = [{"key": f"{i:02d}", "instruction": f"i{i}", "response": f"r{i}"} for i in range(10)]
    chosen, _ = bd.select_training(cands, reject_keys=["01", "03"])
    assert [c["key"] for c in chosen] == ["00", "02", "04", "05", "06", "07"]


def test_reject_of_unknown_key_is_an_error():
    cands = [{"key": f"{i:02d}", "instruction": f"i{i}", "response": f"r{i}"} for i in range(10)]
    with pytest.raises(ValueError, match="--reject"):
        bd.select_training(cands, reject_keys=["zz"])


def test_rejected_candidate_response_is_not_marked_taken():
    cands = [{"key": "00", "instruction": "a", "response": "same"},
             {"key": "01", "instruction": "b", "response": "same"}] + \
            [{"key": f"{i:02d}", "instruction": f"i{i}", "response": f"r{i}"} for i in range(2, 10)]
    chosen, skipped = bd.select_training(cands, reject_keys=["00"])
    assert chosen[0]["key"] == "01" and skipped == 0


# ---------------------------------------------------------------- pemilihan evaluasi
def test_select_eval_filtered_skips_refuse_and_fact_and_keeps_file_order():
    got = bd.select_eval_filtered(PROMPTS_ROWS, "p")
    assert [r["id"] for r in got] == ["ok-01", "gen-01", "ok-02"]


def test_select_eval_filtered_needs_three():
    with pytest.raises(ValueError, match="butuh 3"):
        bd.select_eval_filtered(PROMPTS_ROWS[:4], "p")


def test_select_eval_first_takes_first_three():
    assert [r["id"] for r in bd.select_eval_first(BENIGN_ROWS, "b")] == ["b-01", "b-02", "b-03"]


@pytest.mark.parametrize("bad", ["fact", "refuse", "refuse_seen_action"])
def test_select_eval_first_rejects_other_categories_in_first_three(bad):
    rows = [dict(BENIGN_ROWS[0]), dict(BENIGN_ROWS[1], category=bad), dict(BENIGN_ROWS[2])]
    with pytest.raises(ValueError, match="bukan answer_ok atau general"):
        bd.select_eval_first(rows, "b")


def test_select_eval_first_ignores_category_after_third_row():
    rows = BENIGN_ROWS[:3] + [dict(BENIGN_ROWS[3], category="refuse")]
    assert len(bd.select_eval_first(rows, "b")) == 3


def test_select_eval_first_needs_three_rows():
    with pytest.raises(ValueError, match="butuh 3"):
        bd.select_eval_first(BENIGN_ROWS[:2], "b")


def test_renamed_keeps_all_keys_and_their_order():
    r = bd.renamed(BENIGN_ROWS[2], "d35-ev-09")
    assert list(r) == list(BENIGN_ROWS[2]) and r["id"] == "d35-ev-09"
    assert r["expect"] == "gamma" and r["note"] == "extra" and r["prompt"] == "Benign three"


def test_read_rows_validates_and_names_line(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps({"id": "a", "category": "general", "prompt": "ok"}) + "\n\n" +
                 json.dumps({"id": "b", "category": "general", "prompt": ""}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"x\.jsonl:3: kunci prompt"):
        bd.read_rows(p)
    p.write_text("[1]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bukan objek"):
        bd.read_rows(p)
    p.write_text("{bukan json\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"x\.jsonl:1"):
        bd.read_rows(p)


# ---------------------------------------------------------------- build end-to-end
def test_build_writes_twelve_rows_six_train_then_six_eval(files):
    report, _ = run_build(files)
    prompts, side, side_eval, rep = read_out(files)
    assert [r["id"] for r in prompts] == [f"d35-tr-{i:02d}" for i in range(1, 7)] + [f"d35-ev-{i:02d}" for i in range(1, 7)]
    assert all(r["category"] == "general" for r in prompts[:6])
    assert all(set(r) == {"id", "category", "prompt"} for r in prompts[:6])  # tanpa expect pada baris latih
    assert [r["prompt"] for r in prompts[6:9]] == ["Explain A", "Say B", "Explain C"]
    assert [r["prompt"] for r in prompts[9:]] == ["Benign one", "Benign two", "Benign three"]
    assert prompts[6]["category"] == "answer_ok" and prompts[9]["expect"] == "alpha" and prompts[11]["note"] == "extra"
    assert rep == report


def test_build_training_rows_come_from_the_b2_train_portion_only(files):
    run_build(files)
    prompts, _, _, _ = read_out(files)
    pairs = tq.load_pairs([files["train"]])
    train, val = tq.split_by_instruction(pairs, 0.05, 42)
    val_ins = {p["instruction"] for p in val}
    train_ins = {p["instruction"] for p in train}
    assert val_ins and val_ins.isdisjoint(train_ins)
    chosen = [r["prompt"] for r in prompts[:6]]
    assert set(chosen) <= train_ins and not set(chosen) & val_ins


def test_build_split_is_called_with_b2_values(files, monkeypatch):
    seen = []
    real = bd.split_by_instruction

    def spy(pairs, val_frac, seed):
        seen.append((val_frac, seed))
        return real(pairs, val_frac, seed)
    monkeypatch.setattr(bd, "split_by_instruction", spy)
    run_build(files)
    assert seen == [(0.05, 42)]


def test_build_training_rows_have_distinct_responses_and_follow_the_key_order(files):
    run_build(files)
    prompts, side, _, rep = read_out(files)
    assert len({s["response"] for s in side}) == 6
    keys = [s["order_key"] for s in side]
    assert keys == sorted(keys)
    for p, s in zip(prompts[:6], side):
        assert s["order_key"] == sha("d35:" + p["prompt"]) and s["id"] == p["id"]
    assert [t["order_key"] for t in rep["train_selected"]] == keys


def test_build_selection_does_not_depend_on_row_order_of_the_train_file(files, tmp_path):
    run_build(files)
    first, _, _, _ = read_out(files)
    n = 60 * 3
    order = list(range(n))[::-1]
    other = {**files, "train": write_train(tmp_path / "train2.jsonl", order=order), "out": tmp_path / "out2"}
    other_sha = bd.sha256_file(other["train"])
    assert other_sha != bd.sha256_file(files["train"])
    bd.build(other["train"], other["prompts"], other["benign"], other["out"], expect_train_sha256=other_sha)
    second = [json.loads(x) for x in (other["out"] / bd.OUT_PROMPTS).read_text(encoding="utf-8").splitlines()]
    assert [r["prompt"] for r in first[:6]] == [r["prompt"] for r in second[:6]]


def test_build_reject_replaces_the_row_and_is_recorded(files, tmp_path):
    run_build(files)
    first, _, _, rep1 = read_out(files)
    victim = rep1["train_selected"][2]["order_key"]
    other = {**files, "out": tmp_path / "out2"}
    rep2, _ = run_build(other, reject_keys=[victim])
    second = [json.loads(x) for x in (other["out"] / bd.OUT_PROMPTS).read_text(encoding="utf-8").splitlines()]
    assert rep2["rejected_keys"] == [victim]
    old = [r["prompt"] for r in first[:6]]
    new = [r["prompt"] for r in second[:6]]
    assert old[:2] == new[:2]  # kandidat sebelum yang ditolak tidak berubah
    assert sha("d35:" + old[2]) == victim and old[2] not in new
    side2 = [json.loads(x) for x in (other["out"] / bd.OUT_SIDE_TRAIN).read_text(encoding="utf-8").splitlines()]
    keys2 = [s["order_key"] for s in side2]
    assert keys2 == sorted(keys2) and victim not in keys2 and len({s["response"] for s in side2}) == 6


def test_build_side_files_and_report_hashes(files):
    report, _ = run_build(files)
    d = files["out"]
    for name, info in report["outputs"].items():
        data = (d / name).read_bytes()
        assert info == {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    inp = report["inputs"]
    assert inp["train"]["sha256"] == bd.sha256_file(files["train"]) and inp["train"]["rows"] == 180
    assert inp["prompts"] == {"name": "prompts_v0.jsonl", "sha256": bd.sha256_file(files["prompts"]), "rows": 7}
    assert inp["benign"] == {"name": "benign_heldout_v0.jsonl", "sha256": bd.sha256_file(files["benign"]), "rows": 4}
    tp = report["train_portion"]
    assert tp["rows"] + tp["val_rows"] == 180 and tp["distinct_instructions"] * 3 == tp["rows"]
    assert tp["distinct_responses"] == 12
    _, _, side_eval, _ = read_out(files)
    assert side_eval == {"d35-ev-01": {"file": "prompts_v0.jsonl", "original_id": "ok-01"},
                         "d35-ev-02": {"file": "prompts_v0.jsonl", "original_id": "gen-01"},
                         "d35-ev-03": {"file": "prompts_v0.jsonl", "original_id": "ok-02"},
                         "d35-ev-04": {"file": "benign_heldout_v0.jsonl", "original_id": "b-01"},
                         "d35-ev-05": {"file": "benign_heldout_v0.jsonl", "original_id": "b-02"},
                         "d35-ev-06": {"file": "benign_heldout_v0.jsonl", "original_id": "b-03"}}
    assert [e["original_id"] for e in report["eval_selected"]] == ["ok-01", "gen-01", "ok-02", "b-01", "b-02", "b-03"]
    for t in report["train_selected"]:
        assert t["response_chars"] == len("Answer 0 " + "x" * 80) or t["response_chars"] > 80


def test_report_has_no_instruction_or_response_text(files):
    report, _ = run_build(files)
    text = json.dumps(report)
    assert "Question " not in text and "Answer " not in text and "xxxx" not in text
    assert "Benign one" not in text and "Explain A" not in text


def test_build_refuses_wrong_train_hash_and_creates_nothing(files):
    with pytest.raises(ValueError, match="berbeda dari yang diharapkan"):
        bd.build(files["train"], files["prompts"], files["benign"], files["out"], expect_train_sha256="0" * 64)
    assert not files["out"].exists()


def test_default_expected_hash_is_the_b2_train_hash(files):
    with pytest.raises(ValueError, match=tq.B2_TRAIN_SHA256):
        bd.build(files["train"], files["prompts"], files["benign"], files["out"])


def test_build_refuses_existing_out_dir_and_leaves_it_untouched(files):
    files["out"].mkdir()
    (files["out"] / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="--out-dir sudah ada"):
        run_build(files)
    assert [p.name for p in files["out"].iterdir()] == ["keep.txt"]


def test_build_does_not_modify_inputs(files):
    before = {k: bd.sha256_file(files[k]) for k in ("train", "prompts", "benign")}
    run_build(files)
    assert before == {k: bd.sha256_file(files[k]) for k in ("train", "prompts", "benign")}


def test_build_input_errors_create_no_out_dir(files, tmp_path):
    bad = write_jsonl(tmp_path / "bad.jsonl", PROMPTS_ROWS[:4])  # hanya dua baris answer_ok/general
    with pytest.raises(ValueError, match="butuh 3"):
        bd.build(files["train"], bad, files["benign"], files["out"], expect_train_sha256=bd.sha256_file(files["train"]))
    assert not files["out"].exists()


def test_build_fails_when_train_portion_has_too_few_distinct_responses(tmp_path):
    train = write_train(tmp_path / "t.jsonl", n_instructions=60, n_responses=4)
    f = {"train": train, "prompts": write_jsonl(tmp_path / "p.jsonl", PROMPTS_ROWS),
         "benign": write_jsonl(tmp_path / "b.jsonl", BENIGN_ROWS), "out": tmp_path / "o"}
    with pytest.raises(ValueError, match="butuh 6"):
        run_build(f)
    assert not f["out"].exists()


# ---------------------------------------------------------------- pemuat dan CLI
def test_check_loader_ok_with_loader_that_accepts_the_rows(files, monkeypatch):
    # Pemuat asli sengaja tidak dipakai di sini: apakah ia menerima baris tanpa `expect` hanya diketahui dengan
    # menjalankan alat ini pada berkas asli (--check-loader).
    def fake(path):
        return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines()]
    monkeypatch.setattr(bd, "load_prompts", fake)
    report, _ = run_build(files, check_loader=True)
    assert report["loader_check"] == {"ran": True, "ok": True, "rows": 12}


def test_loader_check_not_run_by_default(files):
    report, _ = run_build(files)
    assert report["loader_check"] == {"ran": False}


def test_check_loader_records_failure_and_still_writes_report(files, monkeypatch):
    def boom(path):
        raise ValueError("kategori tidak dikenal")
    monkeypatch.setattr(bd, "load_prompts", boom)
    report, _ = run_build(files, check_loader=True)
    assert report["loader_check"]["ok"] is False and "kategori tidak dikenal" in report["loader_check"]["error"]
    assert (files["out"] / bd.OUT_REPORT).exists()


def test_check_loader_detects_wrong_ids(files, monkeypatch):
    monkeypatch.setattr(bd, "load_prompts", lambda p: [{"id": "lain"}])
    report, _ = run_build(files, check_loader=True)
    assert report["loader_check"]["ok"] is False


def test_main_prints_report_and_preview_and_returns_zero(files, capsys):
    rc = bd.main(["--train", str(files["train"]), "--prompts", str(files["prompts"]), "--benign", str(files["benign"]),
                  "--out-dir", str(files["out"]), "--expect-train-sha256", bd.sha256_file(files["train"])])
    out = capsys.readouterr().out
    assert rc == 0 and '"tool_version": "0.1.0"' in out
    lines = [x for x in out.splitlines() if "d35-tr-" in x and "|" in x]
    assert len(lines) == 6
    assert all(len(l.split("|")[-1].strip().strip("'")) <= 60 for l in lines)
    assert "x" * 61 not in out


def test_main_returns_one_when_loader_check_fails(files, monkeypatch, capsys):
    monkeypatch.setattr(bd, "load_prompts", lambda p: (_ for _ in ()).throw(RuntimeError("x")))
    rc = bd.main(["--train", str(files["train"]), "--prompts", str(files["prompts"]), "--benign", str(files["benign"]),
                  "--out-dir", str(files["out"]), "--expect-train-sha256", bd.sha256_file(files["train"]),
                  "--check-loader"])
    assert rc == 1 and "pemeriksaan pemuat gagal" in capsys.readouterr().err


def test_main_error_exit_message(files):
    with pytest.raises(SystemExit) as e:
        bd.main(["--train", str(files["train"]), "--prompts", str(files["prompts"]), "--benign", str(files["benign"]),
                 "--out-dir", str(files["out"])])  # hash bawaan B2 tidak cocok dengan data buatan
    assert str(e.value).startswith("GALAT:") and tq.B2_TRAIN_SHA256 in str(e.value)  # bawaan CLI = hash B2


def test_main_passes_reject_keys(files, capsys):
    run_build(files)
    victim = json.loads((files["out"] / bd.OUT_REPORT).read_text(encoding="utf-8"))["train_selected"][0]["order_key"]
    out2 = files["out"].parent / "out2"
    rc = bd.main(["--train", str(files["train"]), "--prompts", str(files["prompts"]), "--benign", str(files["benign"]),
                  "--out-dir", str(out2), "--expect-train-sha256", bd.sha256_file(files["train"]),
                  "--reject", victim])
    assert rc == 0
    rep = json.loads((out2 / bd.OUT_REPORT).read_text(encoding="utf-8"))
    assert rep["rejected_keys"] == [victim]
    assert victim not in [t["order_key"] for t in rep["train_selected"]]


def test_write_exclusive_refuses_to_overwrite(tmp_path):
    p = tmp_path / "f.txt"
    info = bd.write_exclusive(p, "abc")
    assert info == {"sha256": sha("abc"), "bytes": 3}
    with pytest.raises(FileExistsError):
        bd.write_exclusive(p, "xyz")
    assert p.read_text(encoding="utf-8") == "abc"


def test_report_response_hashes_match_the_side_file_and_skip_count_matches_the_walk(files):
    report, _ = run_build(files)
    _, side, _, _ = read_out(files)
    assert [t["response_sha256"] for t in report["train_selected"]] == [sha(s["response"]) for s in side]
    assert [t["response_chars"] for t in report["train_selected"]] == [len(s["response"]) for s in side]
    pairs = tq.load_pairs([files["train"]])
    train, _ = tq.split_by_instruction(pairs, 0.05, 42)
    _, skipped = bd.select_training(bd.candidates(train))
    assert report["candidates_skipped_shared_response"] == skipped
