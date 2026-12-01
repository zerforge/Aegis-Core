"""Perbandingan berpasangan dua hasil eval_hf_mcq.py --rotations K --save-preds (prototipe; versi: __version__).

Untuk tiap benchmark yang sama di kedua hasil (soal yang sama, gold yang sama, sha256 berkas yang sama):
  - akurasi tiap rotasi dan rata-ratanya (rata-rata atas K rotasi = akurasi seimbang posisi bila K=4);
  - selisih rata-rata (B - A) dengan bootstrap berpasangan per soal;
  - rotasi 0 (urutan asli): jumlah soal yang hanya benar di A / hanya di B dan uji tanda eksak dua sisi;
  - 'asli dikurangi rotasi lain' untuk A dan B, dan selisihnya (A - B) dengan bootstrap berpasangan.
Hanya membaca hitungan (tanpa teks soal). Satu run per model; uji berpasangan tidak menghilangkan
perbedaan ukuran model atau perbedaan lain antara A dan B.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_rotation import _ci, _items  # noqa: E402

__version__ = "0.1.0"


def sign_test_p(k, n):
    """p dua sisi eksak (binomial p=0.5) bila k dari n soal tak-sepakat jatuh ke satu sisi."""
    if n == 0:
        return 1.0
    pm = [math.comb(n, j) / 2 ** n for j in range(n + 1)]
    return float("%.3g" % min(1.0, sum(p for p in pm if p <= pm[k] + 1e-15)))


def compare(ba, bb, name, n_boot=4000, seed=1):
    ia, K = _items(ba, f"{name} (A)")
    ib, Kb = _items(bb, f"{name} (B)")
    if K != Kb:
        raise ValueError(f"{name}: jumlah rotasi berbeda ({K} vs {Kb})")
    if not ba.get("file_sha256") or ba.get("file_sha256") != bb.get("file_sha256"):
        raise ValueError(f"{name}: sha256 berkas soal tidak ada atau berbeda")
    da, db = {it["k"]: it for it in ia}, {it["k"]: it for it in ib}
    if len(da) != len(ia) or len(db) != len(ib):
        raise ValueError(f"{name}: id ganda")
    if da.keys() != db.keys():
        raise ValueError(f"{name}: himpunan soal berbeda ({len(da)} vs {len(db)}, "
                         f"selisih {len(da.keys() ^ db.keys())} id)")
    ks = sorted(da)
    if any(da[k]["gold"] != db[k]["gold"] for k in ks):
        raise ValueError(f"{name}: gold berbeda untuk soal yang sama")
    ha = [[int(p == da[k]["gold"]) for p in da[k]["preds"]] for k in ks]
    hb = [[int(p == db[k]["gold"]) for p in db[k]["preds"]] for k in ks]
    n = len(ks)

    def mean(h, idx):
        return sum(sum(h[i]) / K for i in idx) / len(idx)

    def gap(h, idx):
        return sum(h[i][0] - sum(h[i][1:]) / (K - 1) for i in idx) / len(idx)

    all_idx = range(n)
    only_a = sum(ha[i][0] == 1 and hb[i][0] == 0 for i in all_idx)
    only_b = sum(ha[i][0] == 0 and hb[i][0] == 1 for i in all_idx)
    out = {"n": n, "rotations": K,
           "accuracy_by_rotation_a": [round(sum(x[r] for x in ha) / n, 4) for r in range(K)],
           "accuracy_by_rotation_b": [round(sum(x[r] for x in hb) / n, 4) for r in range(K)],
           "mean_accuracy_a": round(mean(ha, all_idx), 4), "mean_accuracy_b": round(mean(hb, all_idx), 4),
           "mean_diff_b_minus_a": round(mean(hb, all_idx) - mean(ha, all_idx), 4),
           "rotation0": {"only_a_correct": only_a, "only_b_correct": only_b,
                         "sign_test_p": sign_test_p(min(only_a, only_b), only_a + only_b)},
           "gap_a": round(gap(ha, all_idx), 4), "gap_b": round(gap(hb, all_idx), 4),
           "gap_diff_a_minus_b": round(gap(ha, all_idx) - gap(hb, all_idx), 4), "bootstrap": None}
    if n_boot:
        rng = random.Random(seed)
        dm, dg = [], []
        for _ in range(n_boot):
            idx = [rng.randrange(n) for _ in range(n)]
            dm.append(mean(hb, idx) - mean(ha, idx))
            dg.append(gap(ha, idx) - gap(hb, idx))
        out["bootstrap"] = {"n": n_boot, "seed": seed, "mean_diff_ci95": _ci(dm), "gap_diff_ci95": _ci(dg)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", required=True, help="JSON eval_hf_mcq.py --rotations K --save-preds (modelA)")
    ap.add_argument("--b", required=True, help="idem (modelB)")
    ap.add_argument("--bench", action="append", required=True, metavar="NAMA")
    ap.add_argument("--bootstrap", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.out and Path(a.out).exists():
        raise SystemExit(f"GALAT: sudah ada: {a.out}")
    ra = json.loads(Path(a.a).read_text(encoding="utf-8"))
    rb = json.loads(Path(a.b).read_text(encoding="utf-8"))
    report = {"script_version": __version__,
              "a": {"model_id": ra.get("model_id"), "revision": ra.get("commit_hash")},
              "b": {"model_id": rb.get("model_id"), "revision": rb.get("commit_hash")}, "benchmarks": {}}
    try:
        for name in a.bench:
            for tag, res in (("A", ra), ("B", rb)):
                if name not in res.get("benchmarks", {}):
                    raise SystemExit(f"GALAT: bench {name!r} tidak ada di hasil {tag}")
            report["benchmarks"][name] = compare(ra["benchmarks"][name], rb["benchmarks"][name],
                                                 name, a.bootstrap, a.seed)
    except ValueError as e:
        raise SystemExit(f"GALAT: {e}")
    for name, r in report["benchmarks"].items():
        bs = r["bootstrap"]
        print(f"== {name}: n={r['n']} K={r['rotations']} rata2 A={r['mean_accuracy_a']} B={r['mean_accuracy_b']} "
              f"B-A={r['mean_diff_b_minus_a']} {bs['mean_diff_ci95'] if bs else ''} | rotasi0 hanya-A="
              f"{r['rotation0']['only_a_correct']} hanya-B={r['rotation0']['only_b_correct']} "
              f"p={r['rotation0']['sign_test_p']} | asli-minus-lain A={r['gap_a']} B={r['gap_b']} "
              f"A-B={r['gap_diff_a_minus_b']} {bs['gap_diff_ci95'] if bs else ''}")
    if a.out:
        with open(a.out, "x", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
    return report


if __name__ == "__main__":
    main()
