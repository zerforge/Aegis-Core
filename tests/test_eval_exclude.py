"""Tes eval_exclude.py. Data sintetis; hanya numpy + stdlib (tanpa torch)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_exclude as ex  # noqa: E402

EOS = 9
# tiga dokumen: [p p r r EOS] [p r EOS] [p p p r r r EOS]; p=prompt (mask 0), r=respons (mask 1)
TOK = np.array([1, 2, 3, 4, EOS, 1, 3, EOS, 1, 2, 5, 3, 4, 6, EOS], dtype=np.uint16)
MASK = np.array([0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1], dtype=np.uint8)


def test_exclude_mengosongkan_hanya_dokumen_dipilih_dan_tidak_mengubah_asli():
    orig = MASK.copy()
    new, removed = ex.exclude_docs_from_mask(TOK, MASK, EOS, [1])
    assert removed == 2  # dokumen 1: respons 1 token + EOS
    assert new.tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
    assert MASK.tolist() == orig.tolist()
    new2, removed2 = ex.exclude_docs_from_mask(TOK, MASK, EOS, [0, 2, 2])
    assert removed2 == 3 + 4  # dokumen 0: 3 target; dokumen 2: 4 target; duplikat diabaikan
    assert new2.tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]


def test_indeks_di_luar_jangkauan_dan_panjang_tak_sama_ditolak():
    with pytest.raises(ValueError, match="di luar jangkauan"):
        ex.exclude_docs_from_mask(TOK, MASK, EOS, [3])
    with pytest.raises(ValueError):
        ex.exclude_docs_from_mask(TOK, MASK[:-1], EOS, [0])


def test_region_targets_tidak_menghitung_ekor_dan_posisi_nol():
    # T=4, panjang 10: jendela i=0 (posisi 1..4) dan i=4 (posisi 5..8); posisi 0 dan 9 tidak dinilai
    m = np.zeros(10, dtype=np.uint8)
    m[[0, 1, 4, 5, 8, 9]] = 1
    assert ex.region_targets(m, 4) == 4
    assert ex.region_targets(np.ones(4, dtype=np.uint8), 4) == 0  # tidak ada jendela penuh


def test_read_line_numbers(tmp_path):
    p = tmp_path / "l.txt"
    p.write_text("5\n\n3\n5\n", encoding="utf-8")
    assert ex.read_line_numbers(p) == [3, 5]
    for bad in ("x\n", "0\n", "-2\n", "\n\n"):
        p.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            ex.read_line_numbers(p)


def _setup(tmp_path, blank=False, skipped=0, docs=3):
    j = tmp_path / "e_eval.jsonl"
    rows = [json.dumps({"prompt": f"p{i}", "response": f"r{i}"}) for i in range(3)]
    j.write_text(("\n" if blank else "") + rows[0] + "\n\n" + rows[1] + "\n" + rows[2] + "\n",
                 encoding="utf-8")
    meta = {"eos_id": EOS, "shards": {"e_eval.bin": {
        "input_sha256": ex.sha256_file(j), "docs": docs, "skipped_special": skipped,
        "skipped_empty": 0}}}
    lines = tmp_path / "lines.txt"
    return j, meta, lines


def test_plan_memetakan_nomor_baris_fisik_ke_indeks_dokumen(tmp_path):
    j, meta, lines = _setup(tmp_path)  # baris fisik: 1=doc0, 2=kosong, 3=doc1, 4=doc2
    lines.write_text("4\n1\n", encoding="utf-8")
    idx, info = ex.plan_exclusion(meta, ["e_eval.bin"], TOK, MASK, j, lines)
    assert idx == [0, 2] and info["excluded_docs"] == 2 and info["lines"] == [1, 4]
    assert info["eval_jsonl_sha256"] == meta["shards"]["e_eval.bin"]["input_sha256"]


def test_plan_menolak_pemetaan_yang_tidak_pasti(tmp_path):
    j, meta, lines = _setup(tmp_path)
    lines.write_text("2\n", encoding="utf-8")  # baris kosong
    with pytest.raises(ValueError, match="bukan baris tak kosong"):
        ex.plan_exclusion(meta, ["e_eval.bin"], TOK, MASK, j, lines)
    lines.write_text("1\n", encoding="utf-8")
    bad = json.loads(json.dumps(meta)); bad["shards"]["e_eval.bin"]["input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sha256"):
        ex.plan_exclusion(bad, ["e_eval.bin"], TOK, MASK, j, lines)
    bad = json.loads(json.dumps(meta)); bad["shards"]["e_eval.bin"]["skipped_special"] = 1
    with pytest.raises(ValueError, match="melewati"):
        ex.plan_exclusion(bad, ["e_eval.bin"], TOK, MASK, j, lines)
    bad = json.loads(json.dumps(meta)); bad["shards"]["e_eval.bin"]["docs"] = 2
    with pytest.raises(ValueError, match="docs di meta"):
        ex.plan_exclusion(bad, ["e_eval.bin"], TOK, MASK, j, lines)
    with pytest.raises(ValueError, match="satu shard"):
        ex.plan_exclusion(meta, ["a", "b"], TOK, MASK, j, lines)


def test_plan_menolak_token_atau_mask_yang_tidak_konsisten(tmp_path):
    j, meta, lines = _setup(tmp_path)
    lines.write_text("1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="jumlah EOS"):
        ex.plan_exclusion(meta, ["e_eval.bin"], TOK[:-1], MASK[:-1], j, lines)
    tok = TOK.copy(); tok[-1] = 1; tok[3] = EOS  # 3 EOS tetap, tetapi token terakhir bukan EOS
    with pytest.raises(ValueError, match="terakhir"):
        ex.plan_exclusion(meta, ["e_eval.bin"], tok, MASK, j, lines)
    m = MASK.copy(); m[4] = 0
    with pytest.raises(ValueError, match="mask EOS"):
        ex.plan_exclusion(meta, ["e_eval.bin"], TOK, m, j, lines)


def _fake_window_fn(T):
    """Meniru kontrak window_nll tanpa torch: NLL palsu = rata-rata id token target."""
    def fn(shards, masks):
        vals = []
        for s, m in zip(shards, masks):
            s, m = np.asarray(s), np.asarray(m)
            for i in range(0, len(s) - T, T):
                keep = m[i + 1:i + T + 1] != 0
                vals.extend(s[i + 1:i + T + 1][keep].tolist())
        if not vals:
            raise ValueError("tidak ada token target respons yang dievaluasi")
        return {"nll": float(np.mean(vals)), "target_tokens": len(vals)}
    return fn


def test_evaluate_with_exclusion_angka_dihitung_tangan(tmp_path):
    j, meta, lines = _setup(tmp_path)
    meta["shards"]["e_eval.bin"]["tokens"] = len(TOK)
    lines.write_text("3\n", encoding="utf-8")  # baris fisik 3 = dokumen 1
    full, excl, info = ex.evaluate_with_exclusion(
        _fake_window_fn(4), [TOK], [MASK], meta, 4, j, lines)
    # T=4, len 15: jendela i=0,4,8 -> posisi 1..4, 5..8, 9..12; posisi 13,14 tidak dinilai
    # target penuh (mask=1): pos 2,3,4 | 6,7 | 11,12  -> tokens 3,4,9 | 3,9 | 3,4
    assert full["target_tokens"] == 7 and full["nll"] == pytest.approx((3 + 4 + 9 + 3 + 9 + 3 + 4) / 7)
    # tanpa dokumen 1 (pos 5..7): sisa pos 2,3,4 | 11,12 -> 3,4,9 | 3,4
    assert excl["target_tokens"] == 5 and excl["nll"] == pytest.approx((3 + 4 + 9 + 3 + 4) / 5)
    assert info["removed_target_tokens_total"] == 2 and info["removed_target_tokens_evaluated"] == 2
    assert info["excluded_docs"] == 1 and "lines" not in info


def test_evaluate_with_exclusion_mendeteksi_window_fn_yang_tidak_sejajar(tmp_path):
    j, meta, lines = _setup(tmp_path)
    meta["shards"]["e_eval.bin"]["tokens"] = len(TOK)
    lines.write_text("3\n", encoding="utf-8")
    good = _fake_window_fn(4)
    bad = lambda s, m: {**good(s, m), "target_tokens": good(s, m)["target_tokens"] + 1}  # noqa: E731
    with pytest.raises(RuntimeError, match="tidak cocok"):
        ex.evaluate_with_exclusion(bad, [TOK], [MASK], meta, 4, j, lines)


def test_evaluate_with_exclusion_menolak_banyak_shard(tmp_path):
    j, meta, lines = _setup(tmp_path)
    meta["shards"]["e_eval.bin"]["tokens"] = len(TOK)
    meta["shards"]["f_eval.bin"] = {"tokens": 5}
    lines.write_text("1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="satu shard"):
        ex.evaluate_with_exclusion(_fake_window_fn(4), [TOK, TOK], [MASK, MASK], meta, 4, j, lines)


def test_evaluate_with_exclusion_menolak_jumlah_shard_dan_mask_tidak_sejajar_meta(tmp_path):
    j, meta, lines = _setup(tmp_path)
    meta["shards"]["e_eval.bin"]["tokens"] = len(TOK)
    lines.write_text("1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="satu shard"):  # meta satu shard, tetapi dua array
        ex.evaluate_with_exclusion(_fake_window_fn(4), [TOK, TOK], [MASK, MASK], meta, 4, j, lines)
    with pytest.raises(ValueError, match="satu shard"):  # mask kurang
        ex.evaluate_with_exclusion(_fake_window_fn(4), [TOK], [], meta, 4, j, lines)
