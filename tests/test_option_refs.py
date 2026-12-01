"""Tes check_option_refs. Data sintetis; tanpa torch, tanpa jaringan."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_option_refs as cr  # noqa: E402
import eval_hf_mcq as em  # noqa: E402

LET = "ABCD"


@pytest.mark.parametrize("text,expected", [
    ("A and B", {"letter_combo"}),
    ("B only", set()),                                  # satu huruf saja: bukan kombinasi
    ("A, B and D", {"letter_combo"}),
    ("A and B only.", {"letter_combo"}),
    ("Both A and C", {"letter_combo", "letter_phrase"}),
    ("Neither (A) nor (B)", {"letter_combo", "letter_phrase"}),
    ("Either of options A or D is correct", {"letter_phrase"}),
    ("Use option B", {"letter_phrase"}),
    ("Choice C is wrong", {"letter_phrase"}),
    ("All of the above", {"all_none_above"}),
    ("None of the above.", {"all_none_above"}),
    ("none of these options", {"all_none_above"}),
    ("Vitamin A and B12", set()),                       # huruf di dalam teks biasa
    ("Type A and Type B", set()),
    ("Use choice of algorithm A", set()),               # 'choice of' bukan rujukan
    ("an option a user can select", set()),             # huruf kecil bukan huruf opsi
    ("Brute force attack", set()),
])
def test_classify_option(text, expected):
    assert cr.classify_option(text) == expected


def mk(q, opts, ans="A"):
    return {"id": q, "question": q, "options": dict(zip(LET, opts)), "answer": ans}


ITEMS = [mk("q1", ["x1", "x2", "x3", "A and B"]), mk("q2", ["y1", "y2", "y3", "y4"]),
         mk("q3", ["All of the above", "z2", "Option A", "z4"]), mk("q4", ["w1", "w2", "w3", "w4"])]


def key(q):
    return hashlib.sha256(q.encode("utf-8")).hexdigest()[:16]


def test_flag_items_kunci_dan_kategori():
    f = cr.flag_items(ITEMS)
    assert set(f) == {key("q1"), key("q3")}
    assert f[key("q1")] == {"letter_combo"} and f[key("q3")] == {"all_none_above", "letter_phrase"}


def bench_result(rows):
    """rows: [(q, gold, preds)] -> benchmarks[name] dengan K = len(preds)."""
    return {"rotations": len(rows[0][2]),
            "items": [{"k": key(q), "gold": g, "pred": p[0], "preds": p} for q, g, p in rows]}


def test_analyze_membagi_soal_dan_menghitung_tangan():
    # q1,q3 bertanda; q2,q4 tidak. K=2, gold 'A'. hit rotasi0/1: q1 [1,0], q3 [1,0], q2 [1,1], q4 [0,0]
    br = bench_result([("q1", "A", ["A", "B"]), ("q2", "A", ["A", "A"]), ("q3", "A", ["A", "B"]), ("q4", "A", ["B", "B"])])
    r = cr.analyze(ITEMS, br, "x", n_boot=0)
    assert r["n_items_in_file"] == 4 and r["flagged_items"] == 2 and r["flagged_fraction"] == 0.5
    assert r["categories"] == {"letter_combo": 1, "letter_phrase": 1, "all_none_above": 1}
    assert r["flagged_in_scored"] == 2
    rot = r["rotation"]
    assert rot["all"]["n"] == 4 and rot["all"]["accuracy_by_rotation"] == [0.75, 0.25]
    assert rot["all"]["orig_minus_other_rotations"] == 0.5       # 0.75 - 0.25
    assert rot["with_refs"]["n"] == 2 and rot["with_refs"]["accuracy_by_rotation"] == [1.0, 0.0]
    assert rot["with_refs"]["orig_minus_other_rotations"] == 1.0
    assert rot["without_refs"]["n"] == 2 and rot["without_refs"]["accuracy_by_rotation"] == [0.5, 0.5]
    assert rot["without_refs"]["orig_minus_other_rotations"] == 0.0


def test_flagged_in_scored_hanya_menghitung_soal_yang_dinilai():
    # q3 bertanda tetapi tidak dinilai (mis. dilewati karena terlalu panjang): flagged_items=2, dinilai=1
    br = bench_result([("q1", "A", ["A", "B"]), ("q2", "A", ["A", "A"]), ("q4", "A", ["B", "B"])])
    r = cr.analyze(ITEMS, br, "x", n_boot=0)
    assert r["flagged_items"] == 2 and r["flagged_in_scored"] == 1
    assert r["rotation"]["with_refs"]["n"] == 1 and r["rotation"]["without_refs"]["n"] == 2


def test_analyze_tanpa_hasil_hanya_menghitung():
    r = cr.analyze(ITEMS, None, "x")
    assert "rotation" not in r and r["flagged_items"] == 2


def test_analyze_himpunan_kosong_dan_id_tidak_dikenal_dan_kunci_bertabrakan():
    # semua soal bertanda -> without_refs kosong
    all_flag = [mk("a", ["A and B", "1", "2", "3"]), mk("b", ["None of the above", "1", "2", "3"])]
    br = {"rotations": 2, "items": [{"k": key("a"), "gold": "A", "pred": "A", "preds": ["A", "A"]},
                                    {"k": key("b"), "gold": "A", "pred": "A", "preds": ["A", "B"]}]}
    r = cr.analyze(all_flag, br, "x", n_boot=0)
    assert r["rotation"]["without_refs"] is None and r["rotation"]["with_refs"]["n"] == 2
    with pytest.raises(ValueError, match="tidak ada di berkas soal"):
        cr.analyze(ITEMS, bench_result([("zz", "A", ["A", "A"])]), "x", n_boot=0)
    with pytest.raises(ValueError, match="bertabrakan"):
        cr.analyze([mk("q", ["1", "2", "3", "4"]), mk("q", ["5", "6", "7", "8"])], None, "x")


def write_tsv(path, items):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["Question", "Option A", "Option B", "Option C", "Option D", "GT"])
        for it in items:
            w.writerow([it["question"]] + [it["options"][L] for L in LET] + [it["answer"]])


def test_main_ujung_ke_ujung(tmp_path, capsys):
    tsv, out = tmp_path / "b.tsv", tmp_path / "o.json"
    write_tsv(tsv, ITEMS)
    sha = hashlib.sha256(tsv.read_bytes()).hexdigest()
    br = {**bench_result([("q1", "A", ["A", "B"]), ("q2", "A", ["A", "A"]), ("q3", "A", ["A", "B"]),
                          ("q4", "A", ["B", "B"])]), "file_sha256": sha}
    res = tmp_path / "r.json"
    res.write_text(json.dumps({"benchmarks": {"t": br}}))
    rep = cr.main(["--bench", f"t={tsv}", "--result", str(res), "--bootstrap", "0", "--show-examples", "5",
                   "--out", str(out)])
    captured = capsys.readouterr()
    assert rep["benchmarks"]["t"]["flagged_items"] == 2 and rep["benchmarks"]["t"]["file_sha256"] == sha
    assert json.loads(out.read_text())["benchmarks"]["t"]["rotation"]["with_refs"]["n"] == 2
    assert "== t:" in captured.out and "[letter_combo] A and B" in captured.err
    assert "A and B" not in captured.out                         # stdout: hitungan saja
    assert sum(1 for ln in captured.err.splitlines() if ln.startswith("[")) == 3     # N=5 > 3 opsi yang cocok (A and B; All of the above; Option A)
    cr.main(["--bench", f"t={tsv}", "--show-examples", "1"])
    assert sum(1 for ln in capsys.readouterr().err.splitlines() if ln.startswith("[")) == 1  # tutup di N=1
    with pytest.raises(SystemExit, match="sudah ada"):
        cr.main(["--bench", f"t={tsv}", "--out", str(out)])
    res.write_text(json.dumps({"benchmarks": {"t": {**br, "file_sha256": "deadbeef"}}}))
    with pytest.raises(SystemExit, match="sha256"):
        cr.main(["--bench", f"t={tsv}", "--result", str(res)])
    with pytest.raises(SystemExit, match="tidak ada di hasil"):
        cr.main(["--bench", f"nope={tsv}", "--result", str(res)])
    jl = tmp_path / "b.jsonl"
    jl.write_text("")
    with pytest.raises(SystemExit, match="hanya .tsv/.json"):
        cr.main(["--bench", f"t={jl}"])
    assert em.LETTERS == LET
