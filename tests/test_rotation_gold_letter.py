"""Tes analyze_rotation.mcq_by_gold_letter dan --by-gold-letter. Data sintetis; tanpa torch."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_rotation as ar  # noqa: E402


def it(k, gold, preds):
    return {"k": k, "gold": gold, "pred": preds[0], "preds": preds}


def bench(items, K=2):
    return {"rotations": K, "items": items}


# K=2. Gold A: a1 hit [1,1], a2 hit [1,0] -> acc [1.0, 0.5], selisih +0.5.
# Gold B: b1 hit [1,1], b2 hit [0,1] -> acc [0.5, 1.0], selisih -0.5. Tidak ada gold C/D.
B = bench([it("a1", "A", ["A", "A"]), it("a2", "A", ["A", "B"]),
           it("b1", "B", ["B", "B"]), it("b2", "B", ["A", "B"])])


def test_per_huruf_dihitung_tangan_dan_huruf_kosong_dilewati():
    r = ar.mcq_by_gold_letter(B, "x", n_boot=0)
    assert list(r) == ["A", "B"]
    assert r["A"]["n"] == 2 and r["A"]["accuracy_by_rotation"] == [1.0, 0.5]
    assert r["A"]["orig_minus_other_rotations"] == 0.5 and r["A"]["bootstrap"] is None
    assert r["B"]["n"] == 2 and r["B"]["accuracy_by_rotation"] == [0.5, 1.0]
    assert r["B"]["orig_minus_other_rotations"] == -0.5
    assert set(r["A"]) == {"n", "accuracy_by_rotation", "orig_minus_other_rotations", "bootstrap"}


def test_jumlah_n_sama_dengan_total_dan_tiap_stratum_memakai_soalnya_sendiri():
    items = [it(f"i{i}", "ABCD"[i % 4], ["ABCD"[i % 4], "ABCD"[(i + 1) % 4]]) for i in range(10)]
    r = ar.mcq_by_gold_letter(bench(items), "x", n_boot=0)
    assert sum(v["n"] for v in r.values()) == 10
    assert {L: v["n"] for L, v in r.items()} == {"A": 3, "B": 3, "C": 2, "D": 2}


def test_bootstrap_hanya_dalam_stratum():
    # stratum A: tiga soal identik (selisih +1, semua rotasi lain salah) -> CI runtuh ke [1,1].
    # Jika bootstrap memakai semua soal, CI tidak runtuh (ada soal B yang berbeda).
    items = [it(f"a{i}", "A", ["A", "B"]) for i in range(3)] + [it("b1", "B", ["A", "B"])]
    r = ar.mcq_by_gold_letter(bench(items), "x", n_boot=200, seed=1)
    assert r["A"]["orig_minus_other_rotations"] == 1.0
    assert r["A"]["bootstrap"]["ci95"] == [1.0, 1.0] and r["A"]["bootstrap"]["n"] == 200
    assert r["B"]["orig_minus_other_rotations"] == -1.0 and r["B"]["bootstrap"]["ci95"] == [-1.0, -1.0]


def test_seed_dan_n_boot_diteruskan():
    items = [it(f"a{i}", "A", ["A" if i % 3 else "B", "A" if i % 2 else "B"]) for i in range(30)]
    b = bench(items)
    c1 = ar.mcq_by_gold_letter(b, "x", 300, 1)["A"]["bootstrap"]
    c1b = ar.mcq_by_gold_letter(b, "x", 300, 1)["A"]["bootstrap"]
    c2 = ar.mcq_by_gold_letter(b, "x", 300, 2)["A"]["bootstrap"]
    assert c1 == c1b and c1["seed"] == 1 and c2["seed"] == 2 and c1["n"] == 300
    assert c1["ci95"] != c2["ci95"]


def test_gold_di_luar_ABCD_ditolak_dan_hasil_tanpa_preds_ditolak():
    with pytest.raises(ValueError, match="di luar ABCD"):
        ar.mcq_by_gold_letter(bench([it("z", "E", ["A", "B"])]), "x", n_boot=0)
    with pytest.raises(ValueError, match="tanpa --save-preds"):
        ar.mcq_by_gold_letter({"rotations": 2, "items": []}, "x", n_boot=0)


def test_K_diteruskan_ke_stratum():
    # K=3: hit gold A: [1,0,1] -> acc rotasi [1,0,1], selisih 1 - (0+1)/2 = 0.5
    r = ar.mcq_by_gold_letter(bench([it("a", "A", ["A", "B", "A"])], K=3), "x", n_boot=0)
    assert r["A"]["accuracy_by_rotation"] == [1.0, 0.0, 1.0]
    assert r["A"]["orig_minus_other_rotations"] == 0.5


def test_cli_flag_laporan_dan_penolakan(tmp_path, capsys):
    res, out = tmp_path / "r.json", tmp_path / "o.json"
    res.write_text(json.dumps({"benchmarks": {"q": B}}))
    rep = ar.main(["--result", str(res), "--mcq", "q", "--by-gold-letter", "--bootstrap", "0", "--out", str(out)])
    assert rep["mcq_by_gold_letter"]["q"]["B"]["orig_minus_other_rotations"] == -0.5
    assert json.loads(out.read_text())["mcq_by_gold_letter"]["q"]["A"]["n"] == 2
    o = capsys.readouterr().out
    assert "== mcq q per huruf gold asli:" in o and "gold A n=2" in o
    rep3 = ar.main(["--result", str(res), "--mcq", "q", "--by-gold-letter", "--bootstrap", "40", "--seed", "7"])
    assert rep3["mcq_by_gold_letter"]["q"]["A"]["bootstrap"]["seed"] == 7
    assert rep3["mcq_by_gold_letter"]["q"]["A"]["bootstrap"]["n"] == 40
    rep2 = ar.main(["--result", str(res), "--mcq", "q", "--bootstrap", "0"])
    assert rep2["mcq_by_gold_letter"] == {}                       # tanpa flag: tidak ada pemisahan
    with pytest.raises(SystemExit, match="butuh --mcq"):
        ar.main(["--result", str(res), "--confab", "c=tidak_dibaca.jsonl", "--by-gold-letter"])
