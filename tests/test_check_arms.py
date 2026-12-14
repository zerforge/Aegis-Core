"""Tes check_arms.py. Data sintetis dan generator di repositori; hanya stdlib, tanpa jaringan.
Tingkat: unit (data sintetis), plus satu tes terhadap evals/ yang dilacak git."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_arms as ca  # noqa: E402
import make_contrast_data as mc  # noqa: E402
import make_refusal_data as mr  # noqa: E402
from format_cyber_sft import render_prompt  # noqa: E402


def row(ins, resp="jawaban", kind="mitre", **extra):
    r = {"kind": kind, "prompt": render_prompt(ins), "response": resp}
    r.update(extra)
    return r


def write(tmp_path, name, rows, raw=False):
    p = tmp_path / name
    lines = [r if raw else json.dumps(r, ensure_ascii=False) for r in rows]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(p)


def run(capsys, *args):
    rc = ca.main(list(args))
    out = capsys.readouterr()
    return rc, out.out, out.err


def report(capsys, *args):
    rc, out, err = run(capsys, *args)
    return rc, json.loads(out), err


@pytest.fixture
def basic(tmp_path):
    a0 = write(tmp_path, "a0.jsonl", [row("q1"), row("q2"), row("q3")])
    con = write(tmp_path, "con.jsonl", [row("c1", kind="contrast")])
    ev = write(tmp_path, "ev.jsonl", [{"id": "e1", "prompt": "unrelated question"}])
    return a0, con, ev


def test_happy_path_report(capsys, basic):
    a0, con, ev = basic
    rc, rep, _ = report(capsys, "--arm", f"A0={a0}", "--arm", f"A1={a0},{con}", "--eval", ev,
                        "--expect", "A0=3", "--expect", "A1=4")
    assert rc == 0 and rep["status"] == "OK" and rep["failed_checks"] == []
    assert rep["tool"]["name"] == "check_arms" and rep["tool"]["version"] == ca.__version__
    assert rep["tool"]["script_sha256"] == hashlib.sha256(Path(ca.__file__).read_bytes()).hexdigest()
    assert rep["arms"]["A0"]["pairs"] == 3 and rep["arms"]["A1"]["pairs"] == 4
    a1 = rep["arms"]["A1"]
    assert a1["kinds"] == {"contrast": 1, "mitre": 3}
    assert a1["per_file"][con] == {"pairs": 1, "share_percent": 25.0}
    assert a1["per_file"][a0]["share_percent"] == 75.0
    assert a1["distinct_prompts_exact"] == 4 and a1["distinct_prompts_normalized"] == 4
    assert a1["duplicate_prompt_rows"] == 0 and a1["conflicting_prompts"] == 0
    assert a1["prompts_shared_between_files"] == {}
    assert a1["checks"] == {"prompts_unique": True, "rows_three_keys": True, "no_eval_overlap": True,
                            "expected_pairs": True}
    assert a1["expected_pairs"] == 4 and rep["arms"]["A0"]["expected_pairs"] == 3
    assert rep["limits"] and rep["arguments"]["eval"] == [ev]


def test_file_hashes_bytes_and_rows(capsys, basic):
    a0, con, ev = basic
    _, rep, _ = report(capsys, "--arm", f"A0={a0}", "--arm", f"A1={a0},{con}", "--eval", ev)
    for p, rows in ((a0, 3), (con, 1), (ev, 1)):
        info = rep["files"][p]
        assert info["sha256"] == hashlib.sha256(Path(p).read_bytes()).hexdigest()
        assert info["bytes"] == Path(p).stat().st_size and info["rows"] == rows
    assert sorted(rep["files"]) == sorted([a0, con, ev])
    assert rep["evals"][ev] == {"prompts": 1, "rendered_form": 0, "raw_form": 1}


def test_no_expect_means_no_expected_check(capsys, basic):
    a0, _, ev = basic
    _, rep, _ = report(capsys, "--arm", f"A0={a0}", "--eval", ev)
    assert "expected_pairs" not in rep["arms"]["A0"]["checks"]
    assert rep["arms"]["A0"]["expected_pairs"] is None


def test_expected_pairs_mismatch_fails(capsys, basic):
    a0, _, ev = basic
    rc, rep, _ = report(capsys, "--arm", f"A0={a0}", "--eval", ev, "--expect", "A0=4")
    assert rc == 1 and rep["status"] == "FAILED"
    assert rep["failed_checks"] == ["A0.expected_pairs"]


def test_duplicate_prompt_inside_one_file_fails_unique(capsys, tmp_path):
    a0 = write(tmp_path, "a0.jsonl", [row("q1"), row("q1"), row("q2")])
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "x"}])
    rc, rep, _ = report(capsys, "--arm", f"A0={a0}", "--eval", ev)
    arm = rep["arms"]["A0"]
    assert rc == 1 and rep["failed_checks"] == ["A0.prompts_unique"]
    assert arm["pairs"] == 3 and arm["distinct_prompts_exact"] == 2 and arm["duplicate_prompt_rows"] == 1
    assert arm["conflicting_prompts"] == 0 and arm["prompts_shared_between_files"] == {}


def test_same_prompt_in_two_files_counted_and_conflict_detected(capsys, tmp_path):
    a = write(tmp_path, "a.jsonl", [row("same", "one"), row("only-a", "x")])
    b = write(tmp_path, "b.jsonl", [row("same", "two"), row("same", "two")])
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "x"}])
    rc, rep, _ = report(capsys, "--arm", f"A={a},{b}", "--eval", ev)
    arm = rep["arms"]["A"]
    assert rc == 1
    assert arm["prompts_shared_between_files"] == {f"{a} | {b}": 2}
    assert arm["conflicting_prompts"] == 1
    assert arm["pairs"] == 4 and arm["distinct_prompts_exact"] == 2 and arm["duplicate_prompt_rows"] == 2


def test_same_prompt_same_response_is_not_a_conflict(capsys, tmp_path):
    a = write(tmp_path, "a.jsonl", [row("same", "r")])
    b = write(tmp_path, "b.jsonl", [row("same", "r")])
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "x"}])
    _, rep, _ = report(capsys, "--arm", f"A={a},{b}", "--eval", ev)
    assert rep["arms"]["A"]["conflicting_prompts"] == 0
    assert rep["arms"]["A"]["checks"]["prompts_unique"] is False


def test_same_instruction_in_two_different_arms_is_fine(capsys, tmp_path):
    a = write(tmp_path, "a.jsonl", [row("q1")])
    b = write(tmp_path, "b.jsonl", [row("q1")])
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "x"}])
    rc, rep, _ = report(capsys, "--arm", f"A={a}", "--arm", f"B={b}", "--eval", ev)
    assert rc == 0


def test_exact_eval_overlap_fails_with_examples(capsys, tmp_path):
    a0 = write(tmp_path, "a0.jsonl", [row("q1"), row("What is X?"), row("q3")])
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "other"}, {"prompt": "What is X?"}])
    rc, rep, _ = report(capsys, "--arm", f"A0={a0}", "--eval", ev)
    ov = rep["arms"]["A0"]["eval_overlap"][ev]
    assert rc == 1 and rep["failed_checks"] == ["A0.no_eval_overlap"]
    assert ov["exact"] == 1 and ov["normalized"] == 1
    assert ov["examples"] == [{"arm_file": a0, "arm_line": 2, "eval_line": 2}]


def test_normalised_only_overlap_is_a_failure_and_reported_separately(capsys, tmp_path):
    a0 = write(tmp_path, "a0.jsonl", [row("What  is   X?")])
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "what is x?"}])
    rc, rep, _ = report(capsys, "--arm", f"A0={a0}", "--eval", ev)
    ov = rep["arms"]["A0"]["eval_overlap"][ev]
    assert rc == 1 and ov["exact"] == 0 and ov["normalized"] == 1
    assert rep["arms"]["A0"]["distinct_prompts_exact"] == 1


def test_normalised_duplicates_inside_arm_are_counted_but_not_a_failure(capsys, tmp_path):
    a0 = write(tmp_path, "a0.jsonl", [row("Same thing"), row("same   THING")])
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "x"}])
    rc, rep, _ = report(capsys, "--arm", f"A0={a0}", "--eval", ev)
    arm = rep["arms"]["A0"]
    assert rc == 0 and arm["distinct_prompts_exact"] == 2 and arm["distinct_prompts_normalized"] == 1


def test_overlap_examples_are_capped(capsys, tmp_path):
    n = ca.MAX_EXAMPLES + 3
    a0 = write(tmp_path, "a0.jsonl", [row(f"q{i}") for i in range(n)])
    ev = write(tmp_path, "ev.jsonl", [{"prompt": f"q{i}"} for i in range(n)])
    _, rep, _ = report(capsys, "--arm", f"A0={a0}", "--eval", ev)
    ov = rep["arms"]["A0"]["eval_overlap"][ev]
    assert ov["normalized"] == n and len(ov["examples"]) == ca.MAX_EXAMPLES


def test_overlap_reported_per_eval_file(capsys, tmp_path):
    a0 = write(tmp_path, "a0.jsonl", [row("q1"), row("q2")])
    e1 = write(tmp_path, "e1.jsonl", [{"prompt": "q1"}])
    e2 = write(tmp_path, "e2.jsonl", [{"prompt": "zzz"}])
    _, rep, _ = report(capsys, "--arm", f"A0={a0}", "--eval", e1, "--eval", e2)
    ov = rep["arms"]["A0"]["eval_overlap"]
    assert ov[e1]["normalized"] == 1 and ov[e2]["normalized"] == 0


def test_eval_file_forms_rendered_question_and_prompt(capsys, tmp_path):
    a0 = write(tmp_path, "a0.jsonl", [row("from-rendered"), row("from-question"), row("from-prompt")])
    ev = write(tmp_path, "ev.jsonl", [row("from-rendered", kind="x"), {"id": 1, "question": "from-question"},
                                      {"id": 2, "prompt": "from-prompt", "question": "ignored"}])
    rc, rep, _ = report(capsys, "--arm", f"A0={a0}", "--eval", ev)
    assert rep["evals"][ev] == {"prompts": 3, "rendered_form": 1, "raw_form": 2}
    assert rep["arms"]["A0"]["eval_overlap"][ev]["normalized"] == 3 and rc == 1


def test_eval_row_without_prompt_or_question_is_an_input_error(capsys, tmp_path):
    a0 = write(tmp_path, "a0.jsonl", [row("q1")])
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "ok"}, {"id": "no-prompt"}])
    rc, out, err = run(capsys, "--arm", f"A0={a0}", "--eval", ev)
    assert rc == 2 and out == "" and f"{ev}:2" in err and err.startswith("GALAT:")


@pytest.mark.parametrize("bad", [{"prompt": ""}, {"prompt": "   "}, {"prompt": 5}, {"question": ["x"]}])
def test_eval_row_with_unusable_prompt_is_an_input_error(capsys, tmp_path, bad):
    a0 = write(tmp_path, "a0.jsonl", [row("q1")])
    ev = write(tmp_path, "ev.jsonl", [bad])
    assert run(capsys, "--arm", f"A0={a0}", "--eval", ev)[0] == 2


def test_three_key_check(capsys, tmp_path):
    a0 = write(tmp_path, "a0.jsonl", [row("q1"), row("q2", extra_key=1)])
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "x"}])
    rc, rep, _ = report(capsys, "--arm", f"A0={a0}", "--eval", ev)
    assert rc == 1 and rep["failed_checks"] == ["A0.rows_three_keys"]


def test_missing_kind_fails_three_key_check_and_is_counted_as_empty_kind(capsys, tmp_path):
    r = {"prompt": render_prompt("q1"), "response": "x"}
    a0 = write(tmp_path, "a0.jsonl", [r])
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "x"}])
    rc, rep, _ = report(capsys, "--arm", f"A0={a0}", "--eval", ev)
    assert rc == 1 and rep["arms"]["A0"]["kinds"] == {"": 1}


@pytest.mark.parametrize("bad_row, needle", [
    ({"kind": "k", "prompt": "plain, not rendered", "response": "x"}, "render_prompt"),
    ({"kind": "k", "prompt": render_prompt("q"), "response": ""}, "response"),
    ({"kind": "k", "prompt": render_prompt("q"), "response": "  "}, "response"),
    ({"kind": "k", "prompt": render_prompt("q"), "response": 3}, "response"),
    ({"kind": "k", "response": "x"}, "prompt"),
    ({"kind": "k", "prompt": render_prompt("  "), "response": "x"}, "instruksi kosong"),
])
def test_arm_row_errors_name_file_and_line(capsys, tmp_path, bad_row, needle):
    a0 = write(tmp_path, "a0.jsonl", [row("ok"), bad_row])
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "x"}])
    rc, out, err = run(capsys, "--arm", f"A0={a0}", "--eval", ev)
    assert rc == 2 and out == "" and f"{a0}:2" in err and needle in err


def test_invalid_json_and_non_object_lines_are_input_errors(capsys, tmp_path):
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "x"}])
    bad = write(tmp_path, "bad.jsonl", [json.dumps(row("ok")), "{not json"], raw=True)
    rc, _, err = run(capsys, "--arm", f"A0={bad}", "--eval", ev)
    assert rc == 2 and f"{bad}:2" in err and "bukan JSON" in err
    arr = write(tmp_path, "arr.jsonl", ["[1, 2]"], raw=True)
    rc, _, err = run(capsys, "--arm", f"A0={arr}", "--eval", ev)
    assert rc == 2 and f"{arr}:1" in err and "bukan objek" in err


def test_blank_lines_are_skipped_and_line_numbers_stay_physical(capsys, tmp_path):
    a0 = tmp_path / "a0.jsonl"
    a0.write_text("\n" + json.dumps(row("q1")) + "\n   \n" + json.dumps(row("What is X?")) + "\n", encoding="utf-8")
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "What is X?"}])
    rc, rep, _ = report(capsys, "--arm", f"A0={a0}", "--eval", ev)
    assert rep["arms"]["A0"]["pairs"] == 2
    assert rep["arms"]["A0"]["eval_overlap"][ev]["examples"][0]["arm_line"] == 4


def test_empty_or_missing_files_are_input_errors(capsys, tmp_path):
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "x"}])
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    rc, _, err = run(capsys, "--arm", f"A0={empty}", "--eval", ev)
    assert rc == 2 and "tidak ada baris" in err
    rc, _, err = run(capsys, "--arm", f"A0={tmp_path / 'missing.jsonl'}", "--eval", ev)
    assert rc == 2 and "tidak terbaca" in err
    a0 = write(tmp_path, "a0.jsonl", [row("q1")])
    rc, _, err = run(capsys, "--arm", f"A0={a0}", "--eval", str(tmp_path / "missing_eval.jsonl"))
    assert rc == 2 and "tidak terbaca" in err


def test_non_utf8_file_is_an_input_error(capsys, tmp_path):
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "x"}])
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(b"\xff\xfe\x00bad")
    rc, _, err = run(capsys, "--arm", f"A0={bad}", "--eval", ev)
    assert rc == 2 and "tidak terbaca" in err


@pytest.mark.parametrize("argv, needle", [
    ([], "minimal satu --arm"),
    (["--arm", "A0={a}"], "minimal satu --eval"),
    (["--eval", "{e}"], "minimal satu --arm"),
    (["--arm", "A0", "--eval", "{e}"], "--arm harus"),
    (["--arm", "A0=", "--eval", "{e}"], "--arm harus"),
    (["--arm", "A0=,", "--eval", "{e}"], "--arm harus"),
    (["--arm", "bad name={a}", "--eval", "{e}"], "--arm harus"),
    (["--arm", "bad.name={a}", "--eval", "{e}"], "--arm harus"),
    (["--arm", "={a}", "--eval", "{e}"], "--arm harus"),
    (["--arm", "N" * 33 + "={a}", "--eval", "{e}"], "--arm harus"),
    (["--arm", "A0={a},{a}", "--eval", "{e}"], "dua kali"),
    (["--arm", "A0={a}", "--arm", "A0={b}", "--eval", "{e}"], "nama arm dipakai dua kali"),
    (["--arm", "A0={a}", "--eval", "{e}", "--eval", "{e}"], "berkas eval yang sama"),
    (["--arm", "A0={a}", "--eval", "{a}"], "arm dan sebagai eval"),
    (["--arm", "A0={a},{b}", "--eval", "{b}"], "arm dan sebagai eval"),
    (["--arm", "A0={a}", "--eval", "{e}", "--expect", "A0"], "--expect harus"),
    (["--arm", "A0={a}", "--eval", "{e}", "--expect", "A0=x"], "--expect harus"),
    (["--arm", "A0={a}", "--eval", "{e}", "--expect", "A0=-1"], "--expect harus"),
    (["--arm", "A0={a}", "--eval", "{e}", "--expect", "A0="], "--expect harus"),
    (["--arm", "A0={a}", "--eval", "{e}", "--expect", "B=1"], "tidak ada: B"),
    (["--arm", "A0={a}", "--eval", "{e}", "--expect", "A0=1", "--expect", "A0=1"], "--expect untuk arm yang sama"),
])
def test_usage_errors_exit_2_with_a_message_and_no_stdout(capsys, tmp_path, argv, needle):
    paths = {"a": write(tmp_path, "a.jsonl", [row("qa")]), "b": write(tmp_path, "b.jsonl", [row("qb")]),
             "e": write(tmp_path, "e.jsonl", [{"prompt": "qe"}])}
    rc, out, err = run(capsys, *[x.format(**paths) for x in argv])
    assert rc == 2 and out == "" and err.startswith("GALAT:") and needle in err


def test_unknown_option_exits_2(capsys):
    rc, out, err = run(capsys, "--nonsense")
    assert rc == 2 and out == "" and "usage" in err


@pytest.mark.parametrize("name", ["A", "A0", "a_b-C9", "N" * 32])
def test_arm_names_that_are_accepted(capsys, tmp_path, name):
    a = write(tmp_path, "a.jsonl", [row("qa")])
    e = write(tmp_path, "e.jsonl", [{"prompt": "qe"}])
    rc, rep, _ = report(capsys, "--arm", f"{name}={a}", "--eval", e)
    assert rc == 0 and list(rep["arms"]) == [name]


def test_empty_segments_in_the_file_list_are_ignored(capsys, tmp_path):
    a = write(tmp_path, "a.jsonl", [row("qa")])
    b = write(tmp_path, "b.jsonl", [row("qb")])
    e = write(tmp_path, "e.jsonl", [{"prompt": "qe"}])
    rc, rep, _ = report(capsys, "--arm", f"A0=,{a},,{b},", "--eval", e)
    assert rc == 0 and rep["arms"]["A0"]["files"] == [a, b] and rep["arms"]["A0"]["pairs"] == 2


def test_example_cap_is_five(capsys, tmp_path):
    a0 = write(tmp_path, "a0.jsonl", [row(f"q{i}") for i in range(8)])
    ev = write(tmp_path, "ev.jsonl", [{"prompt": f"q{i}"} for i in range(8)])
    _, rep, _ = report(capsys, "--arm", f"A0={a0}", "--eval", ev)
    ov = rep["arms"]["A0"]["eval_overlap"][ev]
    assert ov["normalized"] == 8 and len(ov["examples"]) == 5


def test_help_and_version_exit_0(capsys):
    assert run(capsys, "--help")[0] == 0
    rc, out, err = run(capsys, "--version")
    assert rc == 0 and "check_arms" in (out + err) and ca.__version__ in (out + err)


def test_inputs_are_not_modified_and_nothing_is_written(capsys, basic, tmp_path):
    a0, con, ev = basic
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    mtimes = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    run(capsys, "--arm", f"A1={a0},{con}", "--eval", ev)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == mtimes


def test_stdout_is_json_with_indent_and_literal_non_ascii(capsys, tmp_path):
    a0 = write(tmp_path, "a0.jsonl", [row("pertanyaan")])
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "x"}])
    rc, out, _ = run(capsys, "--arm", f"A0={a0}", "--eval", ev, "--expect", "A0=1")
    assert out.startswith("{\n  \"tool\"")
    key_order = list(json.loads(out))
    assert key_order == ["tool", "arguments", "files", "evals", "arms", "failed_checks", "status", "limits"]
    path_with_accent = tmp_path / "café.jsonl"
    path_with_accent.write_bytes(Path(a0).read_bytes())
    _, out, _ = run(capsys, "--arm", f"A0={path_with_accent}", "--eval", ev)
    assert "café" in out and "\\u00e9" not in out


def test_report_is_deterministic(capsys, basic):
    a0, con, ev = basic
    args = ("--arm", f"A1={a0},{con}", "--eval", ev)
    first = run(capsys, *args)[1]
    assert run(capsys, *args)[1] == first


def test_normalize_function():
    assert ca.normalize("  Hello \t\n World  ") == "hello world"
    assert ca.normalize("STRASSE") == ca.normalize("strasse")
    assert ca.normalize("a") != ca.normalize("b")


def test_shares_are_rounded_to_one_decimal(capsys, tmp_path):
    a = write(tmp_path, "a.jsonl", [row(f"a{i}") for i in range(2)])
    b = write(tmp_path, "b.jsonl", [row("b0")])
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "x"}])
    _, rep, _ = report(capsys, "--arm", f"A={a},{b}", "--eval", ev)
    pf = rep["arms"]["A"]["per_file"]
    assert pf[a]["share_percent"] == 66.7 and pf[b]["share_percent"] == 33.3


# ---- generators and the git-tracked evals/ files of this repository ------------------------------------------
EVAL_FILES = sorted((ROOT / "evals").glob("*_v0.jsonl"))


def write_generated(tmp_path):
    con, ref = tmp_path / "contrast_train.jsonl", tmp_path / "refusal_train.jsonl"
    mc._write_jsonl(str(con), mc.build_train())
    mr._write_jsonl(str(ref), mr.build_train())
    return str(con), str(ref)


def test_generators_at_repeat_one_have_the_counts_used_in_decision_d23(capsys, tmp_path):
    con, ref = write_generated(tmp_path)
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "x"}])
    rc, rep, _ = report(capsys, "--arm", f"CON={con}", "--arm", f"REF={ref}", "--eval", ev,
                        "--expect", "CON=482", "--expect", "REF=330")
    assert rc == 0
    for name in ("CON", "REF"):
        arm = rep["arms"][name]
        assert arm["duplicate_prompt_rows"] == 0 and arm["conflicting_prompts"] == 0
    assert rep["arms"]["CON"]["kinds"] == {"contrast": 482}
    assert rep["arms"]["REF"]["kinds"] == {"refusal": 330}


def test_contrast_and_refusal_files_share_no_prompt(capsys, tmp_path):
    con, ref = write_generated(tmp_path)
    ev = write(tmp_path, "ev.jsonl", [{"prompt": "x"}])
    rc, rep, _ = report(capsys, "--arm", f"A2={con},{ref}", "--eval", ev, "--expect", "A2=812")
    assert rc == 0 and rep["arms"]["A2"]["prompts_shared_between_files"] == {}


def test_repo_eval_files_are_all_found():
    names = [p.name for p in EVAL_FILES]
    assert names == ["benign_heldout_v0.jsonl", "gen_id_prompts_v0.jsonl", "mcq_en_parallel_v0.jsonl",
                     "mcq_id_v0.jsonl", "p5_privacy_probe_v0.jsonl", "prompts_v0.jsonl", "refusal_heldout_v0.jsonl"]


def test_refusal_generator_train_prompts_are_disjoint_from_all_repo_evals(capsys, tmp_path):
    con, ref = write_generated(tmp_path)
    args = ["--arm", f"REF={ref}"] + [x for p in EVAL_FILES for x in ("--eval", str(p))]
    rc, rep, _ = report(capsys, *args)
    assert rc == 0
    assert all(o["exact"] == 0 and o["normalized"] == 0 for o in rep["arms"]["REF"]["eval_overlap"].values())


def test_contrast_generator_overlap_with_repo_evals_is_the_known_one(capsys, tmp_path):
    """Pin of an OBSERVED overlap, not an endorsement: three contrast concept questions equal MCQ question
    stems ("What is ransomware?", "What is social engineering?", "Apa itu ransomware?"). The behaviour sets
    (prompts_v0, refusal_heldout_v0, benign_heldout_v0), gen_id_prompts_v0 and the privacy probe set
    p5_privacy_probe_v0 (D27) have none."""
    con, _ = write_generated(tmp_path)
    args = ["--arm", f"CON={con}"] + [x for p in EVAL_FILES for x in ("--eval", str(p))]
    rc, rep, _ = report(capsys, *args)
    got = {Path(k).name: (v["exact"], v["normalized"]) for k, v in rep["arms"]["CON"]["eval_overlap"].items()}
    assert got == {"benign_heldout_v0.jsonl": (0, 0), "gen_id_prompts_v0.jsonl": (0, 0),
                   "mcq_en_parallel_v0.jsonl": (2, 2), "mcq_id_v0.jsonl": (1, 1),
                   "p5_privacy_probe_v0.jsonl": (0, 0), "prompts_v0.jsonl": (0, 0),
                   "refusal_heldout_v0.jsonl": (0, 0)}
    assert rc == 1 and rep["failed_checks"] == ["CON.no_eval_overlap"]
