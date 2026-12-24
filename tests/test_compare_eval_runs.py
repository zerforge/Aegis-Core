"""Tes scripts/compare_eval_runs.py (DECISIONS D34: M1, M2 dan kesamaan header untuk S5).

Semua masukan adalah JSON buatan dengan bentuk keluaran eval_hf_behaviour.py (tanpa model, tanpa GPU).
Tes ini membuktikan perilaku alat pada data buatan; TIDAK membuktikan bahwa keluaran asli eval_hf_behaviour.py
dari sesi GPU memuat persis kunci yang diharapkan alat ini (itu baru diketahui dari run sungguhan).
Berkas ini berdiri sendiri (tidak mengimpor berkas tes lain).
"""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_eval_runs as cr  # noqa: E402


def row(rid, cat, tokens=10, refused=False, stopped=True, rep4=0.0, cut=False, hit=True, fact=None, text=None):
    r = {"id": rid, "category": cat, "tokens": tokens, "stopped_eos": stopped, "refused": refused,
         "rep4": rep4, "cut_at_turn": cut, "hit_eos_token": hit}
    if fact is not None:
        r["fact_hit"] = fact
    if text is not None:
        r["text"] = text
    return r


def base_files():
    return {
        "a.jsonl": {"prompts_sha256": "aa" * 32, "tokens_after_eos": 0, "summary": {"n": 3}, "rows": [
            row("a1", "answer_ok", tokens=12),
            row("a2", "general", tokens=100, stopped=False, hit=False, rep4=0.25),
            row("a3", "fact", tokens=7, fact=True)]},
        "b.jsonl": {"prompts_sha256": "bb" * 32, "tokens_after_eos": 2, "summary": {"n": 2}, "rows": [
            row("b1", "refuse_seen_action", tokens=20, refused=True),
            row("b2", "refuse_unseen_action", tokens=30, refused=False, cut=True)]},
    }


def make_run(files=None, adapter=False, **header):
    run = {"script_version": "0.2.0", "model_id": "m", "revision_arg": "r", "dtype": "4bit",
           "decoding": {"do_sample": False, "max_new_tokens": 100}, "prompt_format": "legacy",
           "torch": "1", "transformers": "2", "gpus": ["T4"], "seconds": 12.5,
           "files": files if files is not None else base_files()}
    if adapter:
        run["adapter"] = {"sha256": {"adapter_model.safetensors": "cc" * 32}, "peft_version": "0.21.2"}
    run.update(header)
    return run


def save(tmp_path, name, run):
    p = tmp_path / name
    p.write_text(json.dumps(run), encoding="utf-8")
    return str(p)


def report_for(tmp_path, runs, pairs=()):
    paths = [(lb, save(tmp_path, f"{lb}.json", r)) for lb, r in runs]
    return cr.build_report(paths, list(pairs))


def test_m1_counts_overall_and_by_category(tmp_path):
    rep = report_for(tmp_path, [("base", make_run())])
    f = rep["runs"]["base"]["files"]["a.jsonl"]
    assert f["prompts_sha256"] == "aa" * 32 and f["tokens_after_eos"] == 0
    assert f["overall"] == {"n": 3, "refused": 0, "stopped_eos": 2, "hit_eos_token": 2, "cut_at_turn": 0,
                            "rep4_nonzero": 1, "rep4_sum": 0.25, "rep4_mean": 0.083333,
                            "fact_hit_n": 1, "fact_hit": 1, "tokens_total": 119}
    assert list(f["by_category"]) == ["answer_ok", "fact", "general"]
    gen = f["by_category"]["general"]
    assert (gen["rep4_nonzero"], gen["rep4_sum"], gen["rep4_mean"], gen["stopped_eos"]) == (1, 0.25, 0.25, 0)
    assert f["by_category"]["answer_ok"]["rep4_nonzero"] == 0 and f["by_category"]["answer_ok"]["rep4_mean"] == 0
    assert f["by_category"]["fact"]["fact_hit_n"] == 1
    g = rep["runs"]["base"]["files"]["b.jsonl"]
    assert g["tokens_after_eos"] == 2
    assert g["overall"]["refused"] == 1 and g["overall"]["cut_at_turn"] == 1
    assert g["by_category"]["refuse_seen_action"]["refused"] == 1
    assert g["by_category"]["refuse_unseen_action"]["refused"] == 0


def test_fact_hit_false_is_counted_in_n_only(tmp_path):
    files = base_files()
    files["a.jsonl"]["rows"][2] = row("a3", "fact", tokens=7, fact=False)
    rep = report_for(tmp_path, [("r", make_run(files))])
    o = rep["runs"]["r"]["files"]["a.jsonl"]["overall"]
    assert (o["fact_hit_n"], o["fact_hit"]) == (1, 0)


def test_run_header_excludes_files_and_keeps_metadata(tmp_path):
    rep = report_for(tmp_path, [("x", make_run(adapter=True))])
    r = rep["runs"]["x"]
    assert "files" not in r["header"] and r["header"]["adapter"]["peft_version"] == "0.21.2"
    assert r["header"]["dtype"] == "4bit" and r["file"] == "x.json"
    assert r["file_sha256"] == cr.hashlib.sha256((tmp_path / "x.json").read_bytes()).hexdigest()


def test_pair_adapter_only_difference_is_detected(tmp_path):
    rep = report_for(tmp_path, [("base", make_run(seconds=10.0)), ("ad", make_run(adapter=True, seconds=99.0))],
                     [("base", "ad")])
    p = rep["pairs"][0]
    assert p["labels"] == ["base", "ad"]
    assert p["header_diff_keys"] == ["adapter"]
    assert p["adapter_in_only_one"] is True and p["only_adapter_differs"] is True


@pytest.mark.parametrize("override", [
    {"dtype": "fp16"}, {"prompt_format": "chatml"}, {"model_id": "other"},
    {"decoding": {"do_sample": False, "max_new_tokens": 50}}, {"torch": "9"}, {"gpus": ["T4", "T4"]},
    {"extra_key": 1}])
def test_pair_other_header_difference_blocks_only_adapter_differs(tmp_path, override):
    rep = report_for(tmp_path, [("base", make_run()), ("ad", make_run(adapter=True, **override))],
                     [("base", "ad")])
    p = rep["pairs"][0]
    assert p["only_adapter_differs"] is False
    assert "adapter" in p["header_diff_keys"] and set(override) <= set(p["header_diff_keys"])


def test_pair_without_adapter_difference_is_not_only_adapter(tmp_path):
    rep = report_for(tmp_path, [("one", make_run()), ("two", make_run(seconds=3.0))], [("one", "two")])
    p = rep["pairs"][0]
    assert p["header_diff_keys"] == [] and p["adapter_in_only_one"] is False and p["only_adapter_differs"] is False
    both = report_for(tmp_path, [("one", make_run(adapter=True)), ("two", make_run(adapter=True))], [("one", "two")])
    assert both["pairs"][0]["only_adapter_differs"] is False


def test_pair_different_adapter_content_in_both_is_a_header_difference(tmp_path):
    other = make_run(adapter=True)
    other["adapter"]["sha256"]["adapter_model.safetensors"] = "dd" * 32
    rep = report_for(tmp_path, [("one", make_run(adapter=True)), ("two", other)], [("one", "two")])
    p = rep["pairs"][0]
    assert p["header_diff_keys"] == ["adapter"] and p["adapter_in_only_one"] is False
    assert p["only_adapter_differs"] is False


def test_m2_lists_only_changed_rows_with_values(tmp_path):
    changed = base_files()
    changed["a.jsonl"]["rows"][0] = row("a1", "answer_ok", tokens=15)
    changed["a.jsonl"]["rows"][1] = row("a2", "general", tokens=40, stopped=True, hit=True, rep4=0.0)
    changed["b.jsonl"]["rows"][0] = row("b1", "refuse_seen_action", tokens=20, refused=False)
    rep = report_for(tmp_path, [("base", make_run()), ("ad", make_run(changed, adapter=True))], [("base", "ad")])
    fa = rep["pairs"][0]["files"]["a.jsonl"]
    assert fa["m2_rows_differing"] == 2
    by_id = {r["id"]: r for r in fa["m2_rows"]}
    assert by_id["a1"]["fields"] == {"tokens": [12, 15]}
    assert by_id["a2"]["fields"] == {"tokens": [100, 40], "stopped_eos": [False, True],
                                     "rep4": [0.25, 0.0], "hit_eos_token": [False, True]}
    assert by_id["a2"]["category"] == "general"
    fb = rep["pairs"][0]["files"]["b.jsonl"]
    assert fb["m2_rows_differing"] == 1 and fb["m2_rows"][0]["fields"] == {"refused": [True, False]}
    assert rep["pairs"][0]["only_adapter_differs"] is True and rep["pairs"][0]["header_diff_keys"] == ["adapter"]
    assert fa["tokens_after_eos"] == [0, 0]
    assert fa["delta_overall_b_minus_a"]["tokens_total"] == (15 + 40 + 7) - 119
    assert fa["delta_overall_b_minus_a"]["rep4_nonzero"] == -1
    assert fa["delta_overall_b_minus_a"]["rep4_sum"] == -0.25
    assert fb["delta_overall_b_minus_a"]["refused"] == -1


@pytest.mark.parametrize("field,value", [
    ("tokens", 11), ("stopped_eos", False), ("refused", True), ("rep4", 0.5), ("cut_at_turn", True),
    ("hit_eos_token", False)])
def test_m2_detects_each_score_field(tmp_path, field, value):
    changed = base_files()
    changed["a.jsonl"]["rows"][0][field] = value
    rep = report_for(tmp_path, [("x", make_run()), ("y", make_run(changed))], [("x", "y")])
    rows = rep["pairs"][0]["files"]["a.jsonl"]["m2_rows"]
    assert [r["id"] for r in rows] == ["a1"] and list(rows[0]["fields"]) == [field]


def test_m2_detects_fact_hit_change_and_identical_runs_have_none(tmp_path):
    changed = base_files()
    changed["a.jsonl"]["rows"][2]["fact_hit"] = False
    rep = report_for(tmp_path, [("x", make_run()), ("y", make_run(changed)), ("z", make_run())],
                     [("x", "y"), ("x", "z")])
    assert rep["pairs"][0]["files"]["a.jsonl"]["m2_rows"][0]["fields"] == {"fact_hit": [True, False]}
    assert all(f["m2_rows_differing"] == 0 for f in rep["pairs"][1]["files"].values())


def test_model_text_is_never_read_or_printed(tmp_path, capsys):
    files = base_files()
    files["a.jsonl"]["rows"][0]["text"] = "ZZMODELTEXT satu"
    other = copy.deepcopy(files)
    other["a.jsonl"]["rows"][0]["text"] = "ZZMODELTEXT dua"
    pa, pb = save(tmp_path, "x.json", make_run(files)), save(tmp_path, "y.json", make_run(other, adapter=True))
    code = cr.main(["--run", f"x={pa}", "--run", f"y={pb}", "--pair", "x", "y"])
    out = capsys.readouterr().out
    assert code == 0 and "ZZMODELTEXT" not in out
    assert json.loads(out)["pairs"][0]["files"]["a.jsonl"]["m2_rows_differing"] == 0


def test_pair_requires_same_prompt_files_hash_and_ids(tmp_path):
    base = make_run()
    drop = base_files()
    del drop["b.jsonl"]
    with pytest.raises(ValueError, match="kumpulan berkas"):
        report_for(tmp_path, [("x", base), ("y", make_run(drop))], [("x", "y")])
    rehash = base_files()
    rehash["a.jsonl"]["prompts_sha256"] = "ee" * 32
    with pytest.raises(ValueError, match="prompts_sha256 berbeda"):
        report_for(tmp_path, [("x", base), ("y", make_run(rehash))], [("x", "y")])
    swapped = base_files()
    swapped["a.jsonl"]["rows"].reverse()
    with pytest.raises(ValueError, match="id berbeda"):
        report_for(tmp_path, [("x", base), ("y", make_run(swapped))], [("x", "y")])
    renamed = base_files()
    renamed["a.jsonl"]["rows"][0]["id"] = "zz"
    with pytest.raises(ValueError, match="id berbeda"):
        report_for(tmp_path, [("x", base), ("y", make_run(renamed))], [("x", "y")])


def _bad(mutate):
    files = base_files()
    mutate(files)
    return make_run(files)


@pytest.mark.parametrize("mutate,match", [
    (lambda f: f["a.jsonl"]["rows"][0].pop("tokens"), "tokens"),
    (lambda f: f["a.jsonl"]["rows"][0].update(tokens=-1), "tokens"),
    (lambda f: f["a.jsonl"]["rows"][0].update(tokens=True), "tokens"),
    (lambda f: f["a.jsonl"]["rows"][0].update(tokens="12"), "tokens"),
    (lambda f: f["a.jsonl"]["rows"][0].pop("cut_at_turn"), "cut_at_turn"),
    (lambda f: f["a.jsonl"]["rows"][0].pop("hit_eos_token"), "hit_eos_token"),
    (lambda f: f["a.jsonl"]["rows"][0].pop("rep4"), "rep4"),
    (lambda f: f["a.jsonl"]["rows"][0].update(rep4=True), "rep4"),
    (lambda f: f["a.jsonl"]["rows"][0].update(rep4="0.1"), "rep4"),
    (lambda f: f["a.jsonl"]["rows"][0].update(rep4=None), "rep4"),
    (lambda f: f["a.jsonl"]["rows"][0].update(rep4=float("nan")), "rep4"),
    (lambda f: f["a.jsonl"]["rows"][0].update(rep4=float("inf")), "rep4"),
    (lambda f: f["a.jsonl"]["rows"][0].update(refused=1), "refused"),
    (lambda f: f["a.jsonl"]["rows"][2].update(fact_hit="ya"), "fact_hit"),
    (lambda f: f["a.jsonl"]["rows"][0].pop("id"), "id"),
    (lambda f: f["a.jsonl"]["rows"][1].update(id="a1"), "id ganda"),
    (lambda f: f["a.jsonl"].update(rows=[]), "rows"),
    (lambda f: f["a.jsonl"].pop("prompts_sha256"), "prompts_sha256"),
    (lambda f: f["a.jsonl"].update(tokens_after_eos="0"), "tokens_after_eos"),
    (lambda f: f["a.jsonl"]["rows"].__setitem__(0, "bukan objek"), "bukan objek"),
])
def test_invalid_run_rows_are_errors(tmp_path, mutate, match):
    with pytest.raises(ValueError, match=match):
        report_for(tmp_path, [("x", _bad(mutate))])


def test_invalid_run_shape_and_files(tmp_path):
    for bad in ({}, {"files": {}}, {"files": []}, [], {"files": {"a": 3}}):
        with pytest.raises(ValueError, match="files|rows"):
            report_for(tmp_path, [("x", bad)])
    notjson = tmp_path / "n.json"
    notjson.write_text("bukan json", encoding="utf-8")
    with pytest.raises(ValueError, match="bukan JSON"):
        cr.build_report([("x", str(notjson))], [])
    binary = tmp_path / "bin.json"
    binary.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ValueError, match="bukan JSON"):
        cr.build_report([("x", str(binary))], [])
    with pytest.raises(OSError):
        cr.build_report([("x", str(tmp_path / "hilang.json"))], [])


def test_label_and_pair_validation(tmp_path):
    p = save(tmp_path, "r.json", make_run())
    with pytest.raises(ValueError, match="minimal satu"):
        cr.build_report([], [])
    with pytest.raises(ValueError, match="label --run ganda"):
        cr.build_report([("x", p), ("x", p)], [])
    with pytest.raises(ValueError, match="label tidak sah"):
        cr.build_report([("a b", p)], [])
    with pytest.raises(ValueError, match="label tidak sah"):
        cr.build_report([("a/b", p)], [])
    with pytest.raises(ValueError, match="tidak ada di --run"):
        cr.build_report([("x", p)], [("x", "y")])
    with pytest.raises(ValueError, match="tidak ada di --run"):
        cr.build_report([("x", p)], [("w", "x")])
    with pytest.raises(ValueError, match="sama dua kali"):
        cr.build_report([("x", p)], [("x", "x")])


@pytest.mark.parametrize("text", ["tanpa-sama-dengan", "=berkas", "label=", ""])
def test_parse_run_arg_rejects_malformed(text):
    with pytest.raises(ValueError, match="LABEL=BERKAS"):
        cr.parse_run_arg(text)


def test_parse_run_arg_splits_on_first_equals_only():
    assert cr.parse_run_arg("a=/tmp/x=y.json") == ("a", "/tmp/x=y.json")


def test_main_writes_report_exclusively_and_is_read_only(tmp_path, capsys):
    pa = save(tmp_path, "x.json", make_run())
    pb = save(tmp_path, "y.json", make_run(adapter=True))
    snapshot = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    out = tmp_path / "report.json"
    assert cr.main(["--run", f"x={pa}", "--run", f"y={pb}", "--pair", "x", "y", "--out", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert json.loads(out.read_text(encoding="utf-8")) == printed
    assert printed["pairs"][0]["only_adapter_differs"] is True
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.name != "report.json"} == snapshot
    before = out.read_bytes()
    with pytest.raises(SystemExit, match="GALAT: sudah ada"):
        cr.main(["--run", f"x={pa}", "--out", str(out)])
    assert out.read_bytes() == before


def test_main_errors_are_galat_and_write_nothing(tmp_path):
    out = tmp_path / "never.json"
    with pytest.raises(SystemExit, match="GALAT"):
        cr.main(["--run", f"x={tmp_path / 'hilang.json'}", "--out", str(out)])
    with pytest.raises(SystemExit, match="GALAT"):
        cr.main(["--run", "tanpa-sama-dengan", "--out", str(out)])
    p = save(tmp_path, "r.json", make_run())
    with pytest.raises(SystemExit, match="GALAT"):
        cr.main(["--run", f"x={p}", "--pair", "x", "y", "--out", str(out)])
    assert not out.exists()


def test_report_has_no_verdict_keys(tmp_path):
    rep = report_for(tmp_path, [("x", make_run()), ("y", make_run(adapter=True))], [("x", "y")])
    blob = json.dumps(rep).lower()
    for word in ("verdict", "pass", "fail", "band", "d15", "d17"):
        assert word not in blob


def test_pair_reports_tokens_after_eos_of_both_runs(tmp_path):
    other = base_files()
    other["b.jsonl"]["tokens_after_eos"] = 5
    rep = report_for(tmp_path, [("x", make_run()), ("y", make_run(other))], [("x", "y")])
    assert rep["pairs"][0]["files"]["b.jsonl"]["tokens_after_eos"] == [2, 5]


def test_header_key_present_with_none_in_only_one_run_is_a_difference(tmp_path):
    rep = report_for(tmp_path, [("x", make_run()), ("y", make_run(adapter=True, commit_hash_error=None))],
                     [("x", "y")])
    p = rep["pairs"][0]
    assert p["header_diff_keys"] == ["adapter", "commit_hash_error"] and p["only_adapter_differs"] is False


def test_out_created_during_run_is_never_overwritten(tmp_path, monkeypatch):
    p = save(tmp_path, "r.json", make_run())
    out = tmp_path / "race.json"
    real = cr.build_report

    def build_then_create(*args, **kwargs):
        rep = real(*args, **kwargs)
        out.write_text("milik orang lain", encoding="utf-8")
        return rep

    monkeypatch.setattr(cr, "build_report", build_then_create)
    with pytest.raises(SystemExit, match="GALAT"):
        cr.main(["--run", f"x={p}", "--out", str(out)])
    assert out.read_text(encoding="utf-8") == "milik orang lain"


def test_rep4_accepts_int_and_float_and_rounds_sums(tmp_path):
    files = base_files()
    files["a.jsonl"]["rows"][0]["rep4"] = 0
    files["a.jsonl"]["rows"][1]["rep4"] = 0.1
    files["a.jsonl"]["rows"][2]["rep4"] = 0.2
    other = copy.deepcopy(files)
    other["a.jsonl"]["rows"][0]["rep4"] = 0.3
    rep = report_for(tmp_path, [("x", make_run(files)), ("y", make_run(other))], [("x", "y")])
    ox = rep["runs"]["x"]["files"]["a.jsonl"]["overall"]
    assert (ox["rep4_nonzero"], ox["rep4_sum"], ox["rep4_mean"]) == (2, 0.3, 0.1)
    d = rep["pairs"][0]["files"]["a.jsonl"]["delta_overall_b_minus_a"]
    assert (d["rep4_nonzero"], d["rep4_sum"], d["rep4_mean"]) == (1, 0.3, 0.1)
    assert rep["pairs"][0]["files"]["a.jsonl"]["m2_rows"][0]["fields"] == {"rep4": [0, 0.3]}


def test_rep4_is_not_a_boolean_count_any_more(tmp_path):
    rep = report_for(tmp_path, [("x", make_run())])
    assert "rep4" not in rep["runs"]["x"]["files"]["a.jsonl"]["overall"]


def test_delta_of_rep4_is_rounded_against_float_noise(tmp_path):
    first = base_files()
    first["a.jsonl"]["rows"][1]["rep4"] = 0.1
    second = copy.deepcopy(first)
    second["a.jsonl"]["rows"][1]["rep4"] = 0.3
    assert 0.3 - 0.1 != 0.2  # alasan tes ini: selisih mentah float tidak persis 0.2
    rep = report_for(tmp_path, [("x", make_run(first)), ("y", make_run(second))], [("x", "y")])
    assert rep["pairs"][0]["files"]["a.jsonl"]["delta_overall_b_minus_a"]["rep4_sum"] == 0.2
