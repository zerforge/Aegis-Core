"""Tes compare_rotation. Data sintetis dengan nilai dihitung tangan; tanpa torch, tanpa jaringan."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_rotation as cr  # noqa: E402

SHA = "abc"


def bench(rows, sha=SHA, K=None):
    """rows: [(k, gold, preds)]; preds = huruf prediksi dalam huruf asli per rotasi."""
    K = K or len(rows[0][2])
    return {"rotations": K, "file_sha256": sha,
            "items": [{"k": k, "gold": g, "pred": p[0], "preds": p} for k, g, p in rows]}


# gold 'A' di semua soal; hit = pred == 'A'.  A: [1,1] [1,0] [0,0] [1,1]   B: [1,0] [0,0] [1,1] [1,0]
A = bench([("i1", "A", ["A", "A"]), ("i2", "A", ["A", "B"]), ("i3", "A", ["B", "B"]), ("i4", "A", ["A", "A"])])
B = bench([("i1", "A", ["A", "B"]), ("i2", "A", ["B", "B"]), ("i3", "A", ["A", "A"]), ("i4", "A", ["A", "B"])])


def test_sign_test_dihitung_tangan():
    assert cr.sign_test_p(0, 3) == 0.25          # probs 1/8,3/8,3/8,1/8 -> 1/8 + 1/8
    assert cr.sign_test_p(1, 2) == 1.0           # probs .25,.5,.25 -> semua <= .5
    assert cr.sign_test_p(0, 0) == 1.0
    assert cr.sign_test_p(0, 10) == 0.00195      # 2/1024 = 0.001953125 -> 3 angka penting


def test_compare_dihitung_tangan_tanpa_bootstrap():
    r = cr.compare(A, B, "x", n_boot=0)
    assert r["n"] == 4 and r["rotations"] == 2 and r["bootstrap"] is None
    assert r["accuracy_by_rotation_a"] == [0.75, 0.5] and r["accuracy_by_rotation_b"] == [0.75, 0.25]
    assert r["mean_accuracy_a"] == 0.625 and r["mean_accuracy_b"] == 0.5
    assert r["mean_diff_b_minus_a"] == -0.125
    assert r["rotation0"] == {"only_a_correct": 1, "only_b_correct": 1, "sign_test_p": 1.0}
    assert r["gap_a"] == 0.25 and r["gap_b"] == 0.5 and r["gap_diff_a_minus_b"] == -0.25


def test_tiga_rotasi_dihitung_tangan():
    a = bench([("i1", "A", ["A", "B", "B"]), ("i2", "A", ["A", "A", "B"])])
    b = bench([("i1", "A", ["B", "B", "B"]), ("i2", "A", ["A", "A", "B"])])
    r = cr.compare(a, b, "x", n_boot=0)
    assert r["rotations"] == 3
    assert r["accuracy_by_rotation_a"] == [1.0, 0.5, 0.0] and r["accuracy_by_rotation_b"] == [0.5, 0.5, 0.0]
    assert r["mean_accuracy_a"] == 0.5 and r["mean_accuracy_b"] == 0.3333     # (0.5+0.5+0)/3, bukan /2
    assert r["mean_diff_b_minus_a"] == -0.1667
    assert r["gap_a"] == 0.75 and r["gap_b"] == 0.25 and r["gap_diff_a_minus_b"] == 0.5


def test_urutan_argumen_membalik_tanda():
    r = cr.compare(B, A, "x", n_boot=0)
    assert r["mean_diff_b_minus_a"] == 0.125 and r["gap_diff_a_minus_b"] == 0.25


def test_rotasi0_satu_sisi_dan_uji_tanda():
    a = bench([(f"i{n}", "A", ["B", "B"]) for n in range(10)])
    b = bench([(f"i{n}", "A", ["A", "B"]) for n in range(10)])
    r = cr.compare(a, b, "x", n_boot=0)
    assert r["rotation0"] == {"only_a_correct": 0, "only_b_correct": 10, "sign_test_p": 0.00195}
    assert r["mean_diff_b_minus_a"] == 0.5 and r["gap_a"] == 0.0 and r["gap_b"] == 1.0


def test_bootstrap_deterministik_seed_berpengaruh_dan_memuat_estimasi():
    gl = "ABCD"
    ra = [(f"i{n}", "A", ["A", "A" if n % 3 else "B"]) for n in range(60)]
    rb = [(f"i{n}", "A", ["A" if n % 2 else "B", "A" if n % 5 else "C"]) for n in range(60)]
    a, b = bench(ra), bench(rb)
    x = cr.compare(a, b, "x", n_boot=400, seed=1)
    y = cr.compare(a, b, "x", n_boot=400, seed=1)
    z = cr.compare(a, b, "x", n_boot=400, seed=7)
    assert x["bootstrap"] == y["bootstrap"] and x["bootstrap"]["seed"] == 1 and gl
    assert z["bootstrap"]["seed"] == 7
    assert x["bootstrap"]["mean_diff_ci95"] != z["bootstrap"]["mean_diff_ci95"]   # seed mengubah pengambilan ulang
    lo, hi = x["bootstrap"]["mean_diff_ci95"]
    assert lo <= x["mean_diff_b_minus_a"] <= hi
    assert x["gap_diff_a_minus_b"] != 0
    lo, hi = x["bootstrap"]["gap_diff_ci95"]
    assert lo <= x["gap_diff_a_minus_b"] <= hi


def test_menolak_ketidakcocokan():
    with pytest.raises(ValueError, match="sha256"):
        cr.compare(A, {**B, "file_sha256": "zzz"}, "x", n_boot=0)
    with pytest.raises(ValueError, match="sha256"):
        cr.compare({**A, "file_sha256": None}, {**B, "file_sha256": None}, "x", n_boot=0)
    with pytest.raises(ValueError, match="rotasi berbeda"):
        cr.compare(A, bench([(k, "A", ["A"] * 3) for k in ("i1", "i2", "i3", "i4")]), "x", n_boot=0)
    with pytest.raises(ValueError, match="himpunan soal berbeda"):
        cr.compare(A, bench([("i1", "A", ["A", "A"]), ("i2", "A", ["A", "A"]),
                             ("i3", "A", ["A", "A"]), ("zz", "A", ["A", "A"])]), "x", n_boot=0)
    with pytest.raises(ValueError, match="gold berbeda"):
        cr.compare(A, bench([("i1", "B", ["A", "A"]), ("i2", "A", ["A", "A"]),
                             ("i3", "A", ["A", "A"]), ("i4", "A", ["A", "A"])]), "x", n_boot=0)
    dup = bench([("i1", "A", ["A", "A"]), ("i1", "A", ["A", "A"]), ("i3", "A", ["A", "A"]), ("i4", "A", ["A", "A"])])
    with pytest.raises(ValueError, match="id ganda"):
        cr.compare(dup, B, "x", n_boot=0)


def test_main_ujung_ke_ujung_dan_tolak_timpa(tmp_path, capsys):
    pa, pb, out = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "o.json"
    pa.write_text(json.dumps({"model_id": "m-a", "commit_hash": "r1", "benchmarks": {"q": A}}))
    pb.write_text(json.dumps({"model_id": "m-b", "commit_hash": "r2", "benchmarks": {"q": B}}))
    rep = cr.main(["--a", str(pa), "--b", str(pb), "--bench", "q", "--bootstrap", "50", "--out", str(out)])
    assert rep["a"]["model_id"] == "m-a" and rep["b"]["revision"] == "r2"
    assert json.loads(out.read_text())["benchmarks"]["q"]["mean_diff_b_minus_a"] == -0.125
    assert "== q:" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="sudah ada"):
        cr.main(["--a", str(pa), "--b", str(pb), "--bench", "q", "--out", str(out)])
    pc = tmp_path / "c.json"
    pc.write_text(json.dumps({"model_id": "m-c", "benchmarks": {"other": B}}))
    with pytest.raises(SystemExit, match="tidak ada di hasil B"):
        cr.main(["--a", str(pa), "--b", str(pc), "--bench", "q"])
    with pytest.raises(SystemExit, match="tidak ada di hasil A"):
        cr.main(["--a", str(pc), "--b", str(pb), "--bench", "q"])
