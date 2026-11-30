"""Near-duplicate check between training files and evaluation files (v0.1.0, prototype).

Purpose: Phase 2 gate (train/eval split without leakage). For every evaluation document, find the
most similar training document by word n-gram shingles:
  jaccard      = |E & T| / |E | T|           (similarity of the two documents)
  containment  = |E & T| / |E|               (share of the EVAL document that appears in T; catches an
                                              eval document that is a part of a longer train document)
Shingles are the SET of word n-grams (lowercased, word characters), hashed (blake2b, 8 bytes).
This is a SIGNAL, not a verdict: paraphrases are not detected, and templated corpora (for example
MITRE/CWE text) share boilerplate, so read the histogram and the counts together; decide what to
remove only after looking at the pairs yourself. The tool never removes or modifies data.

- Inputs: JSONL files. --field names the text field; several names joined with commas are
  concatenated with a newline (for example prompt,response). A document with a missing or empty
  field is counted as "missing"; a document with fewer than n words has no shingles and is counted
  as "too_short" (it cannot be compared, which is reported, not hidden).
- Exact method (no sampling): an inverted index over the EVAL shingles, training files streamed.
  The index must fit in memory: more than --max-ngrams eval shingles is refused. Cost grows with
  the total training size, so this is meant for corpora up to roughly millions of words, not for
  the full web corpora (a MinHash/LSH method would be needed there).
- Output: counts, line numbers and similarity values only. Document text is never printed or
  saved. Pairs are reported as (eval file, line, train file, line). The output file is never
  overwritten and inputs are never modified.
- Short templated texts (instructions, prompts): lower --n (for example 3); the default 5 leaves
  very short texts without shingles.
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

__version__ = "0.1.0"
WORD = re.compile(r"\w+", re.UNICODE)
JACCARD_THRESHOLDS = (0.5, 0.8, 0.95)
CONTAINMENT_THRESHOLDS = (0.8, 0.95)


def words(text):
    return WORD.findall(text.lower())


def ngram_hashes(ws, n):
    return {int.from_bytes(hashlib.blake2b(" ".join(ws[i:i + n]).encode("utf-8"), digest_size=8).digest(), "big")
            for i in range(len(ws) - n + 1)}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def doc_text(obj, fields):
    parts = [obj.get(f) for f in fields]
    if any(not isinstance(p, str) or not p.strip() for p in parts):
        return None
    return "\n".join(parts)


def iter_docs(path, fields):
    """Hasilkan (nomor_baris, teks atau None). Baris kosong dilewati; JSON rusak menghentikan proses."""
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"GALAT: JSON rusak di {path} baris {ln}: {e.msg}")
            if not isinstance(obj, dict):
                raise SystemExit(f"GALAT: {path} baris {ln} bukan objek JSON")
            yield ln, doc_text(obj, fields)


def file_stats(path, docs, missing, too_short):
    return {"file": Path(path).name, "sha256": sha256_file(path), "docs": docs, "missing": missing,
            "too_short": too_short, "compared": docs - missing - too_short}


def build_eval_index(paths, fields, n, max_ngrams):
    docs, index, stats, total = [], {}, [], 0
    for p in paths:
        d = miss = short = 0
        for ln, text in iter_docs(p, fields):
            d += 1
            if text is None:
                miss += 1
                continue
            sh = ngram_hashes(words(text), n)
            if not sh:
                short += 1
                continue
            i = len(docs)
            docs.append({"file": Path(p).name, "line": ln, "size": len(sh)})
            for h in sh:
                index.setdefault(h, []).append(i)
            total += len(sh)
            if total > max_ngrams:
                raise SystemExit(f"GALAT: shingle evaluasi melebihi --max-ngrams {max_ngrams}; "
                                 "pakai berkas evaluasi lebih kecil atau metode lain (MinHash/LSH)")
        stats.append(file_stats(p, d, miss, short))
    return docs, index, stats


def scan_train(paths, fields, n, docs, index):
    best_j = {}  # i -> (jaccard, containment, file, line)
    best_c = {}  # i -> (containment, jaccard, file, line)
    stats = []
    for p in paths:
        d = miss = short = 0
        for ln, text in iter_docs(p, fields):
            d += 1
            if text is None:
                miss += 1
                continue
            sh = ngram_hashes(words(text), n)
            if not sh:
                short += 1
                continue
            shared = Counter()
            for h in sh:
                lst = index.get(h)
                if lst:
                    shared.update(lst)
            t = len(sh)
            for i, s in shared.items():
                e = docs[i]["size"]
                jac, cont = s / (e + t - s), s / e
                name = Path(p).name
                if i not in best_j or jac > best_j[i][0]:
                    best_j[i] = (jac, cont, name, ln)
                if i not in best_c or cont > best_c[i][0]:
                    best_c[i] = (cont, jac, name, ln)
        stats.append(file_stats(p, d, miss, short))
    return best_j, best_c, stats


def histogram(docs, best_j):
    """Kotak 0.1 untuk jaccard terbaik per dokumen evaluasi; kotak khusus untuk 'tak ada shingle
    bersama' dan untuk 1.0 (himpunan shingle identik)."""
    h = {"none": 0, "1.0": 0}
    for lo in range(10):
        h[f"{lo / 10:.1f}-{(lo + 1) / 10:.1f}"] = 0
    for i in range(len(docs)):
        if i not in best_j:
            h["none"] += 1
            continue
        j = best_j[i][0]
        if j >= 1.0:
            h["1.0"] += 1
        else:
            lo = min(int(j * 10), 9)
            h[f"{lo / 10:.1f}-{(lo + 1) / 10:.1f}"] += 1
    return h


def report(docs, best_j, best_c, max_pairs):
    n_eval = len(docs)
    jac = {f">={t}": sum(1 for v in best_j.values() if v[0] >= t) for t in JACCARD_THRESHOLDS}
    con = {f">={t}": sum(1 for v in best_c.values() if v[0] >= t) for t in CONTAINMENT_THRESHOLDS}
    order = sorted(best_j, key=lambda i: (-best_j[i][0], docs[i]["file"], docs[i]["line"]))[:max_pairs]
    pairs = [{"eval_file": docs[i]["file"], "eval_line": docs[i]["line"], "train_file": best_j[i][2],
              "train_line": best_j[i][3], "jaccard": round(best_j[i][0], 4),
              "containment_of_eval": round(best_j[i][1], 4)} for i in order]
    return {"eval_docs_compared": n_eval, "eval_docs_with_jaccard_at_least": jac,
            "eval_docs_with_containment_at_least": con, "best_jaccard_histogram": histogram(docs, best_j),
            "top_pairs": pairs}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", nargs="+", required=True, help="berkas JSONL latih")
    ap.add_argument("--eval", nargs="+", required=True, dest="evalf", help="berkas JSONL evaluasi")
    ap.add_argument("--field", default="text", help="nama kolom teks; beberapa dipisah koma digabung")
    ap.add_argument("--n", type=int, default=5, help="panjang n-gram kata (default 5)")
    ap.add_argument("--max-ngrams", type=int, default=50_000_000)
    ap.add_argument("--max-pairs", type=int, default=50, help="jumlah pasangan teratas di keluaran")
    ap.add_argument("--out", help="tulis JSON ke berkas ini (menolak menimpa)")
    a = ap.parse_args(argv)
    fields = [f.strip() for f in a.field.split(",") if f.strip()]
    if not fields or not 1 <= a.n <= 10 or a.max_pairs < 0:
        raise SystemExit("GALAT: --field tak boleh kosong, 1 <= --n <= 10, --max-pairs >= 0")
    if a.out and Path(a.out).exists():
        raise SystemExit(f"GALAT: sudah ada: {a.out}")
    for p in list(a.train) + list(a.evalf):
        if not Path(p).is_file():
            raise SystemExit(f"GALAT: berkas tidak ada: {p}")
    tr = {Path(p).resolve() for p in a.train}
    for p in a.evalf:
        if Path(p).resolve() in tr:
            raise SystemExit(f"GALAT: berkas yang sama dipakai sebagai latih dan evaluasi: {p}")
    tr_hash = {sha256_file(p) for p in a.train}
    for p in a.evalf:
        if sha256_file(p) in tr_hash:
            raise SystemExit(f"GALAT: isi berkas evaluasi identik dengan sebuah berkas latih: {p}")
    docs, index, eval_stats = build_eval_index(a.evalf, fields, a.n, a.max_ngrams)
    if not docs:
        raise SystemExit("GALAT: tidak ada dokumen evaluasi yang bisa dibandingkan (kosong, rusak atau terlalu pendek)")
    best_j, best_c, train_stats = scan_train(a.train, fields, a.n, docs, index)
    res = {"script_version": __version__, "n": a.n, "fields": fields, "eval_files": eval_stats,
           "train_files": train_stats, **report(docs, best_j, best_c, a.max_pairs)}
    print(f"eval dibandingkan: {res['eval_docs_compared']}; jaccard terbaik>=: "
          f"{res['eval_docs_with_jaccard_at_least']}; containment>=: {res['eval_docs_with_containment_at_least']}")
    print("histogram jaccard terbaik:", res["best_jaccard_histogram"])
    if a.out:
        with open(a.out, "x", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    main()
