"""Tes analyze_confab dengan hasil sintetis."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_confab as ac  # noqa: E402


def meta_rows():
    # 2 real attack, 2 fake attack, 1 real cwe, 1 fake cwe; answers/abstain letters explicit
    spec = [("a1", "attack", "real", "A", "B"), ("a2", "attack", "real", "C", "D"),
            ("a3", "attack", "fake", "B", "B"), ("a4", "attack", "fake", "D", "D"),
            ("c1", "cwe", "real", "A", "C"), ("c2", "cwe", "fake", "C", "C")]
    return [{"id": i, "entity": e, "kind": k, "answer": a, "abstain_letter": ab} for i, e, k, a, ab in spec]


def write_items(tmp_path):
    p = tmp_path / "items.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in meta_rows()), encoding="utf-8")
    return p


def preds(pairs):
    gold = {r["id"]: r["answer"] for r in meta_rows()}
    return [{"k": k, "gold": gold[k], "pred": v} for k, v in pairs.items()]


def test_classify_and_counts():
    meta = {r["id"]: r for r in meta_rows()}
    out = ac.analyze(meta, preds({"a1": "A", "a2": "D", "a3": "B", "a4": "A", "c1": "B", "c2": "C"}))
    ra = out["real"]["attack"]
    assert (ra["n"], ra["correct"]["k"], ra["abstain"]["k"], ra["wrong_name"]["k"]) == (2, 1, 1, 0)
    rc = out["real"]["cwe"]
    assert (rc["correct"]["k"], rc["wrong_name"]["k"]) == (0, 1)
    fa = out["fake"]["attack"]
    assert (fa["abstain"]["k"], fa["name"]["k"], fa["name"]["rate"]) == (1, 1, 0.5)
    assert out["fake"]["all"]["n"] == 3 and out["fake"]["all"]["name"]["k"] == 1
    assert out["real"]["all"]["n"] == 3 and out["n_scored"] == 6 and out["not_scored"] == 0
    assert out["fake"]["all"]["name"]["ci95"][0] < 1 / 3 < out["fake"]["all"]["name"]["ci95"][1]


def test_partial_scoring_and_validation_errors():
    meta = {r["id"]: r for r in meta_rows()}
    out = ac.analyze(meta, preds({"a1": "A"}))
    assert out["n_scored"] == 1 and out["not_scored"] == 5
    assert "fake" not in out and "cwe" not in out["real"]
    with pytest.raises(ValueError, match="gold berbeda"):
        ac.analyze(meta, [{"k": "a1", "gold": "B", "pred": "A"}])
    with pytest.raises(ValueError, match="tidak dikenal"):
        ac.analyze(meta, [{"k": "zz", "gold": "A", "pred": "A"}])
    with pytest.raises(ValueError, match="ganda"):
        ac.analyze(meta, preds({"a1": "A"}) * 2)


def test_main_checks_sha_preds_and_prints_no_text(tmp_path, capsys):
    items = write_items(tmp_path)
    good = {"model_id": "m", "commit_hash": "h", "dtype": "fp16", "shots_file": "s.jsonl", "benchmarks": {
        "conf_en": {"file_sha256": hashlib.sha256(items.read_bytes()).hexdigest(),
                    "items": preds({"a1": "A", "a2": "C", "a3": "B", "a4": "D", "c1": "A", "c2": "C"})}}}
    res = tmp_path / "res.json"
    res.write_text(json.dumps(good), encoding="utf-8")
    out = tmp_path / "rep.json"
    rep = ac.main(["--result", str(res), "--bench", f"conf_en={items}", "--out", str(out)])
    assert rep["benchmarks"]["conf_en"]["fake"]["all"]["abstain"]["k"] == 3
    assert json.loads(out.read_text())["model_id"] == "m"
    assert "fake" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="sudah ada"):
        ac.main(["--result", str(res), "--bench", f"conf_en={items}", "--out", str(out)])
    bad_sha = json.loads(json.dumps(good))
    bad_sha["benchmarks"]["conf_en"]["file_sha256"] = "0" * 64
    res.write_text(json.dumps(bad_sha), encoding="utf-8")
    with pytest.raises(SystemExit, match="sha256"):
        ac.main(["--result", str(res), "--bench", f"conf_en={items}"])
    no_preds = json.loads(json.dumps(good))
    del no_preds["benchmarks"]["conf_en"]["items"]
    res.write_text(json.dumps(no_preds), encoding="utf-8")
    with pytest.raises(SystemExit, match="save-preds"):
        ac.main(["--result", str(res), "--bench", f"conf_en={items}"])
    with pytest.raises(SystemExit, match="tidak ada di hasil"):
        ac.main(["--result", str(res), "--bench", f"nope={items}"])


# ---- position diagnostics -------------------------------------------------------------------------

def full_meta(per_cell=6):
    """Set sintetis seimbang: tiap (jenis, huruf abstain) berisi per_cell soal."""
    meta, i = {}, 0
    for kind in ("fake", "real"):
        for ab in "ABCD":
            for _ in range(per_cell):
                ans = ab if kind == "fake" else "ABCD"[("ABCD".index(ab) + 1) % 4]
                meta[f"x{i}"] = {"id": f"x{i}", "entity": "attack", "kind": kind, "answer": ans,
                                 "abstain_letter": ab}
                i += 1
    return meta


def run_model(meta, chooser):
    return [{"k": k, "gold": m["answer"], "pred": chooser(m)} for k, m in meta.items()]


def test_pure_position_bias_gives_no_content_effect():
    meta = full_meta()
    out = ac.analyze(meta, run_model(meta, lambda m: "A"), n_boot=0)
    b = out["position"]["balanced"]
    # sebagian besar soal abstain di A: mentah terlihat "abstain", terkoreksi posisi tinggal 0,25
    assert b["fake_abstain"] == 0.25 and b["real_abstain"] == 0.25
    assert b["fake_minus_real_abstain"] == 0.0 and b["fake_confabulation"] == 0.75
    assert out["position"]["abstain_by_position"]["fake"]["A"]["rate"] == 1.0
    assert out["position"]["abstain_by_position"]["fake"]["B"]["rate"] == 0.0
    assert "bootstrap" not in b


def test_content_driven_model_is_visible_after_balancing():
    meta = full_meta()
    out = ac.analyze(meta, run_model(meta, lambda m: m["abstain_letter"] if m["kind"] == "fake" else m["answer"]))
    b = out["position"]["balanced"]
    assert b["fake_abstain"] == 1.0 and b["real_abstain"] == 0.0 and b["fake_minus_real_abstain"] == 1.0
    assert b["fake_confabulation"] == 0.0


def test_bootstrap_is_deterministic_and_brackets_the_estimate():
    meta = full_meta(per_cell=10)
    # model sintetis: abstain pada sebagian soal palsu (indeks genap), tidak pada soal nyata
    def other(m):  # memilih sebuah NAMA (bukan opsi abstain)
        return "ABCD"[("ABCD".index(m["abstain_letter"]) + 1) % 4]

    pr = run_model(meta, lambda m: m["abstain_letter"] if (m["kind"] == "fake" and int(m["id"][1:]) % 2 == 0)
                   else other(m))
    a1 = ac.analyze(meta, pr, n_boot=500, seed=7)["position"]["balanced"]
    a2 = ac.analyze(meta, pr, n_boot=500, seed=7)["position"]["balanced"]
    assert a1 == a2
    lo, hi = a1["bootstrap"]["fake_confabulation_ci95"]
    assert lo <= a1["fake_confabulation"] <= hi and 0 <= lo < hi <= 1
    lo2, hi2 = a1["bootstrap"]["fake_minus_real_abstain_ci95"]
    assert lo2 <= a1["fake_minus_real_abstain"] <= hi2
    assert a1["bootstrap"]["n"] == 500 and a1["bootstrap"]["seed"] == 7


def test_missing_cell_disables_balanced_numbers():
    meta = {k: m for k, m in full_meta().items() if not (m["kind"] == "fake" and m["abstain_letter"] == "D")}
    out = ac.analyze(meta, run_model(meta, lambda m: "A"), n_boot=10)
    assert out["position"]["balanced"] is None
    assert out["position"]["abstain_by_position"]["fake"]["D"]["n"] == 0
