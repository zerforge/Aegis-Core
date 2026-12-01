"""Tes rotasi opsi (eval_hf_mcq) dan analyze_rotation. Data sintetis; tanpa torch, tanpa jaringan."""
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_rotation as ar  # noqa: E402
import eval_hf_mcq as em  # noqa: E402

LET = "ABCD"


def item(i="1", ans="A", right="right", others=("w1", "w2", "w3"), q="q"):
    texts = list(others)
    texts.insert(LET.index(ans), right)
    return {"id": i, "question": q, "options": dict(zip(LET, texts)), "answer": ans}


def test_rotate_item_dihitung_tangan():
    it = {"id": "1", "question": "q", "options": {"A": "a", "B": "b", "C": "c", "D": "d"}, "answer": "C"}
    r1 = em.rotate_item(it, 1)
    assert r1["options"] == {"A": "b", "B": "c", "C": "d", "D": "a"} and r1["answer"] == "B"
    r3 = em.rotate_item(it, 3)
    assert r3["options"] == {"A": "d", "B": "a", "C": "b", "D": "c"} and r3["answer"] == "D"
    assert em.rotate_item(it, 0) == it and it["options"]["A"] == "a"  # asli tidak berubah
    with pytest.raises(ValueError):
        em.rotate_item(it, 4)


@pytest.mark.parametrize("ans", LET)
def test_rotasi_menjaga_teks_jawaban_dan_unrotate_memulihkan_huruf(ans):
    it = item(ans=ans)
    for r in range(4):
        ri = em.rotate_item(it, r)
        assert ri["options"][ri["answer"]] == "right"          # teks jawaban benar tetap di huruf jawaban
        assert sorted(ri["options"].values()) == sorted(it["options"].values())
        for L in LET:                                          # huruf pada soal diputar -> huruf asli
            assert it["options"][em.unrotate_letter(L, r)] == ri["options"][L]


def _encode(text):
    return list(text)


def _last_options(text):
    block = text.rsplit("Question:", 1)[1]
    return dict(re.findall(r"^([A-D])\. (.*)$", block, re.M))


def oracle(ids):
    opts = _last_options("".join(ids))
    return [1.0 if opts[L] == "right" else 0.0 for L in LET], 0.9


def always_a(ids):
    return [1.0, 0.0, 0.0, 0.0], 0.9


def test_score_items_oracle_benar_di_semua_rotasi_dan_huruf_rotasi_dihitung_tangan():
    recs, too_long = em.score_items([item(ans="A")], [], 4, _encode, oracle, 10**6)
    assert too_long == 0
    rc = recs[0]
    assert rc["preds"] == ["A"] * 4 and rc["pred"] == "A"
    assert rc["preds_rot"] == ["A", "D", "C", "B"]             # jawaban di huruf (0-r)%4


def test_score_items_bias_posisi_menyapu_semua_huruf_asli():
    recs, _ = em.score_items([item(ans="C")], [], 4, _encode, always_a, 10**6)
    assert recs[0]["preds_rot"] == ["A"] * 4 and recs[0]["preds"] == ["A", "B", "C", "D"]
    assert recs[0]["pred"] == "A"                              # rotasi 0 (bukan yang terakhir)


def test_score_items_melewati_soal_bila_salah_satu_rotasi_terlalu_panjang():
    big = item("1", ans="A", right="r", others=("bigoption", "w2", "w3"))

    def enc(text):
        return ["x"] * (10 + (1000 if "A. bigoption" in text else 0))
    recs1, tl1 = em.score_items([big], [], 1, enc, always_a, 100)
    recs2, tl2 = em.score_items([big], [], 2, enc, always_a, 100)   # rotasi 1 memuat "A. bigoption"
    assert (len(recs1), tl1) == (1, 0) and (len(recs2), tl2) == (0, 1)


def test_score_items_batas_panjang_tepat_max_len_masih_dinilai():
    def enc(text):
        return ["x"] * 10
    kept, tl_kept = em.score_items([item()], [], 2, enc, always_a, 10)       # panjang == max_len: dinilai
    skipped, tl_skipped = em.score_items([item()], [], 2, enc, always_a, 9)  # panjang > max_len: dilewati
    assert (len(kept), tl_kept) == (1, 0) and (len(skipped), tl_skipped) == (0, 1)


def test_rotation_summary_dihitung_tangan():
    mk = lambda gold, preds, mass: {"item": {"answer": gold}, "preds": preds, "mass": mass}  # noqa: E731
    recs = [mk("A", ["A", "A"], [0.9, 0.8]), mk("B", ["B", "C"], [0.4, 0.7]), mk("C", ["A", "A"], [0.6, 0.5])]
    s = em.rotation_summary(recs, 2)
    assert s["accuracy_by_rotation"] == [0.6667, 0.3333] and s["mean_accuracy_over_rotations"] == 0.5
    assert s["rotation_agreement"] == 0.6667
    assert s["letter_prob_mass"] == {"mean": 0.65, "min": 0.4, "low_fraction": 0.1667}
    with pytest.raises(ValueError):
        em.rotation_summary([], 2)


def test_check_letter_boundary():
    ids = [10, 11, 12, 13]

    def good(t):
        return [1, 2] if t == "Answer:" else [1, 2, {"A": 10, "B": 11, "C": 12, "D": 13}[t[-1]]]

    def merged(t):  # ": " menyatu pada huruf B
        return [1, 2] if t == "Answer:" else ([1, 3] if t.endswith("B") else good(t))
    assert em.check_letter_boundary(good, ids) == {"consistent": True,
                                                   "per_letter": dict.fromkeys(LET, True)}
    r = em.check_letter_boundary(merged, ids)
    assert r["consistent"] is False and r["per_letter"] == {"A": True, "B": False, "C": True, "D": True}


def _write_jsonl(p, rows):
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _rows(n, ids=None):
    return [{"id": (ids or [str(i) for i in range(n)])[i], "question": f"q{i}",
             "options": dict(zip(LET, [f"a{i}", f"b{i}", f"c{i}", f"d{i}"])), "answer": LET[i % 4]}
            for i in range(n)]


def test_validate_benchmarks_lolos_dan_menolak_masalah_sebelum_model_dimuat(tmp_path):
    ok = tmp_path / "ok.jsonl"
    _write_jsonl(ok, _rows(8))
    em.validate_benchmarks([f"ok={ok}"], False, 4, 0)            # tidak ada pengecualian
    dup = tmp_path / "dup.jsonl"
    _write_jsonl(dup, _rows(8, ids=["1", "1", "2", "3", "4", "5", "6", "7"]))
    with pytest.raises(SystemExit, match="duplikat"):
        em.validate_benchmarks([f"dup={dup}"], False, 4, 0)
    few = tmp_path / "few.jsonl"
    _write_jsonl(few, _rows(3))                                  # 3 soal semuanya jadi contoh few-shot
    with pytest.raises(SystemExit, match="tidak ada soal uji"):
        em.validate_benchmarks([f"few={few}"], False, 4, 0)
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "1"}\n', encoding="utf-8")            # kolom hilang
    with pytest.raises(SystemExit, match="bad"):
        em.validate_benchmarks([f"bad={bad}"], False, 4, 0)
    with pytest.raises(SystemExit) as e:                         # semua masalah dilaporkan sekaligus
        em.validate_benchmarks([f"few={few}", f"dup={dup}"], False, 4, 0)
    assert "tidak ada soal uji" in str(e.value) and "duplikat" in str(e.value)


def test_pred_records_dan_summarize_kosong():
    recs = em.pred_records(["k1"], ["A"], ["B"], [["B", "C"]], [["B", "B"]])
    assert recs == [{"k": "k1", "gold": "A", "pred": "B", "preds": ["B", "C"], "preds_rot": ["B", "B"]}]
    assert em.pred_records(["k1"], ["A"], ["B"]) == [{"k": "k1", "gold": "A", "pred": "B"}]
    with pytest.raises(ValueError):
        em.pred_records(["k1"], ["A"], ["B"], [])
    with pytest.raises(ValueError, match="tidak ada soal"):
        em.summarize([], [])


# --- analyze_rotation ------------------------------------------------------------------------
def bench_mcq(rows, K):
    return {"rotations": K, "items": [{"k": f"i{n}", "gold": g, "pred": p[0], "preds": p}
                                      for n, (g, p) in enumerate(rows)]}


def test_mcq_rotation_dihitung_tangan_tanpa_bootstrap():
    # K=3: tiap soal: rotasi 0 benar; dari dua rotasi lain benar 1 dari 2 -> asli 1.0, lain 0.5
    rows = [("A", ["A", "A", "B"]), ("B", ["B", "C", "B"]), ("C", ["C", "C", "A"]), ("D", ["D", "A", "D"])]
    r = ar.mcq_rotation(bench_mcq(rows, 3), "x", n_boot=0)
    assert r["accuracy_by_rotation"] == [1.0, 0.5, 0.5]
    assert r["orig_minus_other_rotations"] == 0.5 and r["bootstrap"] is None
    assert r["rotation_agreement"] == 0.0
    assert r["gold_letter_share_original"] == {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}


def test_mcq_rotation_bootstrap_deterministik_dan_memuat_estimasi():
    rows = [(LET[i % 4], [LET[i % 4], LET[i % 4] if i % 3 else LET[(i + 1) % 4]]) for i in range(60)]
    a = ar.mcq_rotation(bench_mcq(rows, 2), "x", n_boot=500, seed=3)
    b = ar.mcq_rotation(bench_mcq(rows, 2), "x", n_boot=500, seed=3)
    assert a["bootstrap"] == b["bootstrap"]
    lo, hi = a["bootstrap"]["ci95"]
    assert lo <= a["orig_minus_other_rotations"] <= hi and a["orig_minus_other_rotations"] > 0


def test_ci_persentil_dihitung_tangan():
    assert ar._ci(list(range(100))) == [2, 97]                 # int(0.025*100), int(0.975*100)


def test_mcq_rotation_seed_mengubah_pengambilan_ulang():
    rows = [(LET[i % 4], [LET[i % 4], LET[i % 4] if i % 3 else LET[(i + 1) % 4]]) for i in range(60)]
    a = ar.mcq_rotation(bench_mcq(rows, 2), "x", n_boot=500, seed=1)["bootstrap"]
    b = ar.mcq_rotation(bench_mcq(rows, 2), "x", n_boot=500, seed=3)["bootstrap"]
    assert (a["seed"], b["seed"]) == (1, 3) and a["ci95"] != b["ci95"]   # nilai diverifikasi dengan menjalankan


def test_menolak_hasil_tanpa_rotasi_atau_tanpa_preds():
    with pytest.raises(ValueError, match="rotations"):
        ar.mcq_rotation({"rotations": 1, "items": [{"k": "a", "gold": "A", "pred": "A", "preds": ["A"]}]}, "x")
    with pytest.raises(ValueError, match="save-preds"):
        ar.mcq_rotation({"rotations": 4}, "x")
    with pytest.raises(ValueError, match="rotasi"):
        ar.mcq_rotation({"rotations": 4, "items": [{"k": "a", "gold": "A", "pred": "A"}]}, "x")


META = {"f1": {"kind": "fake", "answer": "B", "abstain_letter": "B", "entity": "cwe"},
        "f2": {"kind": "fake", "answer": "C", "abstain_letter": "C", "entity": "cwe"},
        "r1": {"kind": "real", "answer": "A", "abstain_letter": "C", "entity": "cwe"}}


def bench_confab(preds):
    return {"rotations": 4, "items": [{"k": k, "gold": META[k]["answer"], "pred": p[0], "preds": p}
                                      for k, p in preds.items()]}


def test_confab_rotation_dihitung_tangan():
    b = bench_confab({"f1": ["B"] * 4, "f2": ["C", "A", "A", "A"], "r1": ["A", "A", "C", "B"]})
    r = ar.confab_rotation(META, b, "x", n_boot=0)
    assert r["position_balanced"] is True and r["n_scored"] == 3
    assert r["fake"]["abstain"]["k"] == 5 and r["fake"]["abstain"]["n"] == 8      # f1 abstain 4/4, f2 1/4
    assert (r["real"]["correct"]["k"], r["real"]["abstain"]["k"], r["real"]["wrong_name"]["k"]) == (2, 1, 1)
    assert r["fake_confabulation"] == 0.375 and r["fake_minus_real_abstain"] == 0.375   # 1-5/8 ; 5/8-1/4
    assert r["rotation_agreement"] == round(1 / 3, 4)


def test_confab_rotation_menolak_id_tidak_dikenal_gold_berbeda_dan_ganda():
    b = {"rotations": 4, "items": [{"k": "zz", "gold": "A", "pred": "A", "preds": ["A"] * 4}]}
    with pytest.raises(ValueError, match="tidak dikenal"):
        ar.confab_rotation(META, b, "x", n_boot=0)
    b = bench_confab({"f1": ["B"] * 4})
    b["items"][0]["gold"] = "D"
    with pytest.raises(ValueError, match="gold berbeda"):
        ar.confab_rotation(META, b, "x", n_boot=0)
    b = bench_confab({"f1": ["B"] * 4})
    b["items"].append(dict(b["items"][0]))
    with pytest.raises(ValueError, match="ganda"):
        ar.confab_rotation(META, b, "x", n_boot=0)


def test_confab_bukan_empat_rotasi_ditandai_tidak_seimbang():
    b = {"rotations": 2, "items": [{"k": "f1", "gold": "B", "pred": "B", "preds": ["B", "B"]}]}
    assert ar.confab_rotation(META, b, "x", n_boot=0)["position_balanced"] is False


def test_main_ujung_ke_ujung_dan_tolak_sha_berbeda(tmp_path, capsys):
    items = tmp_path / "items.jsonl"
    _write_jsonl(items, [{"id": k, **{x: m[x] for x in ("entity", "kind", "answer", "abstain_letter")}}
                         for k, m in META.items()])
    sha = hashlib.sha256(items.read_bytes()).hexdigest()
    res = tmp_path / "res.json"
    bench = {**bench_confab({"f1": ["B"] * 4, "f2": ["C", "A", "A", "A"], "r1": ["A", "A", "C", "B"]}),
             "file_sha256": sha}
    mcq = bench_mcq([("A", ["A", "B"]), ("B", ["B", "B"])], 2)
    res.write_text(json.dumps({"model_id": "m", "benchmarks": {"c": bench, "q": mcq}}), encoding="utf-8")
    out = tmp_path / "o.json"
    rep = ar.main(["--result", str(res), "--confab", f"c={items}", "--mcq", "q", "--bootstrap", "50",
                   "--out", str(out)])
    assert rep["confab"]["c"]["fake_confabulation"] == 0.375 and rep["mcq"]["q"]["n"] == 2
    assert json.loads(out.read_text())["script_version"] == ar.__version__
    assert "== confab c" in capsys.readouterr().out
    items.write_text(items.read_text() + "\n", encoding="utf-8")   # sha berubah
    with pytest.raises(SystemExit, match="sha256"):
        ar.main(["--result", str(res), "--confab", f"c={items}"])
