"""Opsi yang merujuk opsi lain, dan dampaknya pada selisih rotasi (prototipe; versi: __version__).

Rotasi opsi (eval_hf_mcq.py --rotations K) memutar TEKS opsi. Opsi yang menyebut huruf atau opsi lain
("A and B", "Both A and C", "Option B", "All of the above") menjadi tidak koheren setelah diputar, sehingga
akurasi pada rotasi turun karena alasan yang tidak berkaitan dengan hafalan. Skrip ini:
  1. menghitung soal yang punya opsi seperti itu (aturan regex sederhana; hanya hitungan, kecuali --show-examples);
  2. bila diberi --result (hasil --rotations K --save-preds), mengulang 'asli dikurangi rotasi lain'
     (analyze_rotation.mcq_rotation) untuk semua soal, soal tanpa rujukan, dan soal dengan rujukan.
Aturan regex adalah heuristik: presisi dan recall belum diaudit; --show-examples memperlihatkan teks opsi
yang cocok ke stderr untuk diperiksa pemilik (data berlisensi pihak ketiga: jangan ditempel publik).
Hanya benchmark .tsv (CTIBench) dan .json (CyberMetric); id hasil = 16 heks pertama sha256 pertanyaan.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_hf_mcq as em  # noqa: E402
from analyze_rotation import mcq_rotation  # noqa: E402

__version__ = "0.1.0"
LETTERS = "ABCD"

_L = r"\(?(?-i:[A-D])\)?"
PATTERNS = {
    # seluruh opsi adalah kombinasi huruf: "A and B", "Both A and C", "A, B and D", "B only"
    "letter_combo": re.compile(rf"^\s*(?:(?:both|either|neither)\s+)?{_L}(?:\s*(?:,|and|&|or|nor)\s*{_L})+(?:\s+only)?\s*\.?\s*$",
                               re.I),
    # frasa yang menyebut opsi lain di dalam teks: "both A and B ...", "option B", "answer C"
    "letter_phrase": re.compile(rf"\b(?:(?:both|either|neither)\s+(?:of\s+)?(?:options?\s+)?{_L}\s+(?:and|or|nor)\s+{_L}"
                                rf"|(?:options?|choices?|answers?)\s+{_L})\b", re.I),
    "all_none_above": re.compile(r"\b(?:all|none)\s+of\s+(?:the\s+)?(?:above|these|options|answers|choices)\b", re.I),
}


def classify_option(text):
    return {name for name, rx in PATTERNS.items() if rx.search(text)}


def flag_items(items):
    """{kunci 16 heks: himpunan kategori} hanya untuk soal yang punya opsi seperti itu."""
    flagged = {}
    for it in items:
        cats = set()
        for L in LETTERS:
            cats |= classify_option(it["options"][L])
        if cats:
            flagged[em._key(it)[:16]] = cats
    return flagged


def _subset(bench, keep):
    return {"rotations": bench["rotations"], "items": [i for i in bench["items"] if keep(i["k"])]}


def analyze(items, bench_result, name, n_boot=4000, seed=1, flagger=None, categories=None):
    """items: soal dari loader; bench_result: benchmarks[name] dari hasil eval_hf_mcq (dengan preds).
    flagger(items) -> {kunci16: himpunan kategori} (bawaan flag_items); categories: kunci untuk hitungan kategori."""
    keys = {em._key(it)[:16] for it in items}
    if len(keys) != len(items):
        raise ValueError(f"{name}: dua pertanyaan identik di berkas soal (kunci bertabrakan)")
    flagged = (flagger or flag_items)(items)
    out = {"n_items_in_file": len(items), "flagged_items": len(flagged),
           "flagged_fraction": round(len(flagged) / len(items), 4),
           "categories": {c: sum(c in v for v in flagged.values()) for c in (categories or PATTERNS)}}
    if bench_result is None:
        return out
    scored = [i["k"] for i in bench_result.get("items", [])]
    missing = [k for k in scored if k not in keys]
    if missing:
        raise ValueError(f"{name}: {len(missing)} id di hasil tidak ada di berkas soal (berkas berbeda?)")
    out["flagged_in_scored"] = sum(k in flagged for k in scored)
    out["rotation"] = {}
    for label, keep in (("all", lambda k: True), ("without_refs", lambda k: k not in flagged),
                        ("with_refs", lambda k: k in flagged)):
        sub = _subset(bench_result, keep)
        out["rotation"][label] = mcq_rotation(sub, f"{name}:{label}", n_boot, seed) if sub["items"] else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bench", action="append", required=True, metavar="NAMA=BERKAS")
    ap.add_argument("--result", help="JSON eval_hf_mcq.py --rotations K --save-preds (opsional)")
    ap.add_argument("--bootstrap", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--show-examples", type=int, default=0, help="cetak N teks opsi yang cocok ke stderr")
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
            r = analyze(items, bres, name, a.bootstrap, a.seed)
            r["file_sha256"] = sha
            report["benchmarks"][name] = r
            if a.show_examples:
                print(f"--- contoh opsi yang cocok ({name}); data berlisensi, jangan ditempel publik ---", file=sys.stderr)
                shown = 0
                for it in items:
                    for L in LETTERS:
                        cats = classify_option(it["options"][L])
                        if cats and shown < a.show_examples:
                            print(f"[{','.join(sorted(cats))}] {it['options'][L][:100]}", file=sys.stderr)
                            shown += 1
    except ValueError as e:
        raise SystemExit(f"GALAT: {e}")
    for name, r in report["benchmarks"].items():
        print(f"== {name}: soal bertanda {r['flagged_items']}/{r['n_items_in_file']} ({r['flagged_fraction']}) "
              f"kategori={r['categories']}" + (f" di soal yang dinilai={r['flagged_in_scored']}" if "rotation" in r else ""))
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
