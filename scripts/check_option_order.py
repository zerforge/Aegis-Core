"""Soal yang opsinya sudah tersusun urut pada urutan terbitan, dan dampaknya pada selisih rotasi (prototipe; versi: __version__).

Rotasi opsi (eval_hf_mcq.py --rotations K) memutar teks opsi secara siklik. Opsi yang disusun penulis dengan
urutan alami (angka menaik atau menurun, abjad menaik) menjadi tidak berurutan pada rotasi 1-3, sehingga akurasi
rotasi bisa turun karena alasan yang tidak berkaitan dengan hafalan (penjelasan (d)). Skrip ini:
  1. menghitung soal yang keempat opsinya punya angka pertama yang monoton ketat (naik atau turun) dan soal yang
     opsinya terurut abjad menaik (tanpa membedakan huruf besar/kecil), serta berapa soal yang semua opsinya
     memuat angka. Pembanding kebetulan: bila urutan acak, empat angka berbeda monoton dengan peluang 2/24
     (8,3%) dan empat teks berbeda terurut abjad dengan peluang 1/24 (4,2%). Kelebihan di atas itu mengindikasikan
     penulis memang mengurutkan;
  2. bila diberi --result (hasil --rotations K --save-preds), mengulang 'asli dikurangi rotasi lain' untuk semua
     soal, soal tanpa urutan alami, dan soal dengan urutan alami (analyze() dari check_option_refs.py).
Heuristik: angka = angka desimal pertama di teks opsi (koma ribuan dibuang, tanda minus diabaikan, jadi
"CVE-2021-1" terbaca 2021); urutan menurun abjad, urutan menurut panjang teks, dan susunan lain TIDAK diperiksa.
Hanya hitungan ke stdout. Hanya benchmark .tsv (CTIBench) dan .json (CyberMetric).
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_option_refs as cr  # noqa: E402
import eval_hf_mcq as em  # noqa: E402

__version__ = "0.1.0"
CATEGORIES = ("numeric_monotonic", "alpha_sorted")
_NUM = re.compile(r"\d+(?:\.\d+)?")


def first_numbers(options):
    """Angka pertama tiap opsi A-D, atau None bila ada opsi tanpa angka."""
    vals = []
    for L in cr.LETTERS:
        m = _NUM.search(options[L].replace(",", ""))
        if not m:
            return None
        vals.append(float(m.group()))
    return vals


def _strict(seq, rising=True):
    pairs = list(zip(seq, seq[1:]))
    return all(a < b for a, b in pairs) if rising else all(a > b for a, b in pairs)


def classify_item(item):
    cats = set()
    vals = first_numbers(item["options"])
    if vals is not None and (_strict(vals) or _strict(vals, rising=False)):
        cats.add("numeric_monotonic")
    texts = [item["options"][L].strip().lower() for L in cr.LETTERS]
    if _strict(texts):
        cats.add("alpha_sorted")
    return cats


def flag_items_order(items):
    flagged = {}
    for it in items:
        cats = classify_item(it)
        if cats:
            flagged[em._key(it)[:16]] = cats
    return flagged


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bench", action="append", required=True, metavar="NAMA=BERKAS")
    ap.add_argument("--result", help="JSON eval_hf_mcq.py --rotations K --save-preds (opsional)")
    ap.add_argument("--bootstrap", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.out and Path(a.out).exists():
        raise SystemExit(f"GALAT: sudah ada: {a.out}")
    res = json.loads(Path(a.result).read_text(encoding="utf-8")) if a.result else None
    report = {"script_version": __version__, "benchmarks": {}}
    try:
        for spec in a.bench:
            if "=" not in spec:
                raise SystemExit(f"GALAT: --bench NAMA=BERKAS, dapat {spec!r}")
            name, path = spec.split("=", 1)
            if Path(path).suffix not in (".tsv", ".json"):
                raise ValueError(f"{name}: hanya .tsv/.json (id berbasis pertanyaan); dapat {Path(path).suffix}")
            sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            bres = None
            if res is not None:
                bres = res.get("benchmarks", {}).get(name)
                if bres is None:
                    raise SystemExit(f"GALAT: bench {name!r} tidak ada di hasil")
                if bres.get("file_sha256") != sha:
                    raise SystemExit(f"GALAT: sha256 berkas {path} tidak cocok dengan hasil")
            items, _bad = em.load_bench(path)
            r = cr.analyze(items, bres, name, a.bootstrap, a.seed, flagger=flag_items_order, categories=CATEGORIES)
            r["numeric_parseable"] = sum(first_numbers(it["options"]) is not None for it in items)
            r["file_sha256"] = sha
            report["benchmarks"][name] = r
    except ValueError as e:
        raise SystemExit(f"GALAT: {e}")
    for name, r in report["benchmarks"].items():
        print(f"== {name}: soal bertanda {r['flagged_items']}/{r['n_items_in_file']} ({r['flagged_fraction']}) "
              f"kategori={r['categories']} semua-opsi-berangka={r['numeric_parseable']}"
              + (f" di soal yang dinilai={r['flagged_in_scored']}" if "rotation" in r else ""))
        for label, x in r.get("rotation", {}).items():
            if x is None:
                print(f"   {label}: tidak ada soal")
                continue
            ci = x["bootstrap"]["ci95"] if x["bootstrap"] else None
            print(f"   {label}: n={x['n']} acc/rotasi={x['accuracy_by_rotation']} asli-minus-lain="
                  f"{x['orig_minus_other_rotations']} CI95={ci}")
    if a.out:
        with open(a.out, "x", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
    return report


if __name__ == "__main__":
    main()
