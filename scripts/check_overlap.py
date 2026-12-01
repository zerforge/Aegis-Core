"""Word n-gram overlap between benchmark questions and a text corpus (v0.1.0, prototype).

Purpose: a first, crude check for contamination. For every benchmark item, the share of its word
n-grams that also occur in the corpus. The result is a SIGNAL, not a verdict: a high share suggests
the item text appears in the corpus; a low share does not prove absence (paraphrases, other
corpora, different wording are not detected).

- Benchmarks use the same loaders and formats as eval_hf_mcq.py (.tsv CTIBench, .json
  CyberMetric, .jsonl project format). Corpus: JSONL files with a text field (default "text").
- Two scores per item: "stem" (question text only) and "full" (question plus the four options).
- Text is lowercased and split into word characters; n-grams are hashed (blake2b, 8 bytes).
- ALWAYS include a control benchmark written without access to the corpus (for example the
  project MCQ sets) in the same run: coincidental overlap of generic phrases is then visible.
- Output: counts, ids and fractions only. Question and corpus text are never printed or saved.
- The index is an in-memory set; a corpus above --max-ngrams is refused (use a smaller corpus
  or another method). Inputs are never modified; the output file is never overwritten.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_hf_mcq import LETTERS, load_bench  # noqa: E402

__version__ = "0.1.0"
WORD = re.compile(r"\w+", re.UNICODE)
THRESHOLDS = (0.5, 0.8)
MAX_FLAGGED = 20


def words(text):
    return WORD.findall(text.lower())


def ngram_hash(gram):
    return int.from_bytes(hashlib.blake2b(" ".join(gram).encode("utf-8"), digest_size=8).digest(), "big")


def ngram_hashes(ws, n):
    return {ngram_hash(ws[i:i + n]) for i in range(len(ws) - n + 1)}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_index(paths, field, n, max_ngrams):
    index, stats = set(), []
    for p in paths:
        docs = missing = nwords = 0
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                docs += 1
                text = json.loads(line).get(field)
                if not isinstance(text, str) or not text.strip():
                    missing += 1
                    continue
                ws = words(text)
                nwords += len(ws)
                index |= ngram_hashes(ws, n)
                if len(index) > max_ngrams:
                    raise SystemExit(f"GALAT: indeks melebihi --max-ngrams ({max_ngrams}); korpus terlalu besar untuk alat ini")
        stats.append({"file": Path(p).name, "sha256": sha256_file(p), "docs": docs,
                      "docs_missing_field": missing, "words": nwords})
    return index, stats


def item_text(item, part):
    if part == "stem":
        return item["question"]
    return " ".join([item["question"]] + [item["options"][k] for k in LETTERS])


def score_items(items, index, n, part):
    rows, too_short = [], 0
    for it in items:
        ws = words(item_text(it, part))
        grams = ngram_hashes(ws, n)
        if not grams:
            too_short += 1
            continue
        shared = sum(g in index for g in grams)
        rows.append((it["id"], shared, len(grams), shared / len(grams)))
    fr = [r[3] for r in rows]
    out = {"items_scored": len(rows), "too_short": too_short,
           "with_any_overlap": sum(r[1] > 0 for r in rows),
           "max_fraction": round(max(fr), 4) if fr else None,
           "mean_fraction": round(sum(fr) / len(fr), 4) if fr else None}
    for t in THRESHOLDS:
        out[f"ge_{t}"] = sum(f >= t for f in fr)
    flagged = sorted((r for r in rows if r[3] >= THRESHOLDS[0]), key=lambda r: (-r[3], r[0]))
    out["flagged"] = [{"id": r[0], "shared": r[1], "total": r[2], "fraction": round(r[3], 4)}
                      for r in flagged[:MAX_FLAGGED]]
    return out


def analyze(benches, index, ns, index_by_n):
    res = {}
    for name, (path, items, bad) in benches.items():
        res[name] = {"file": Path(path).name, "sha256": sha256_file(path), "items": len(items),
                     "bad_items": bad, "results": {
                         str(n): {part: score_items(items, index_by_n[n], n, part) for part in ("stem", "full")}
                         for n in ns}}
    return res


def parse_bench(spec):
    if "=" not in spec:
        raise SystemExit(f"GALAT: --bench harus NAMA=BERKAS, dapat {spec!r}")
    name, path = spec.split("=", 1)
    if not name or not path:
        raise SystemExit(f"GALAT: --bench harus NAMA=BERKAS, dapat {spec!r}")
    return name, path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bench", action="append", required=True, help="NAMA=BERKAS (ulangi; sertakan kontrol)")
    ap.add_argument("--corpus", action="append", required=True, help="berkas JSONL korpus (ulangi)")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--n", type=int, nargs="+", default=[8], help="ukuran n-gram kata (default 8)")
    ap.add_argument("--only-reviewed", action="store_true", help="untuk berkas .jsonl proyek")
    ap.add_argument("--max-ngrams", type=int, default=20_000_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if any(n < 2 for n in a.n):
        raise SystemExit("GALAT: --n harus >= 2")
    if Path(a.out).exists():
        raise SystemExit(f"GALAT: sudah ada: {a.out}")
    names = [parse_bench(s)[0] for s in a.bench]
    if len(set(names)) != len(names):
        raise SystemExit("GALAT: nama --bench harus unik")
    benches = {}
    for s in a.bench:
        name, path = parse_bench(s)
        items, bad = load_bench(path, a.only_reviewed)
        benches[name] = (path, items, bad)
    index_by_n, corpus_stats = {}, None
    for n in a.n:
        index_by_n[n], corpus_stats = build_index(a.corpus, a.text_field, n, a.max_ngrams)
    result = {"script_version": __version__, "n_values": a.n, "text_field": a.text_field,
              "only_reviewed": a.only_reviewed, "corpus": corpus_stats,
              "benches": analyze(benches, None, a.n, index_by_n),
              "reading": "Share of an item's word n-grams found in the corpus. A signal only: "
                         "compare against the control benchmark; low values do not prove absence."}
    with open(a.out, "x", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    for name, b in result["benches"].items():
        for n, parts in b["results"].items():
            for part, r in parts.items():
                print(f"{name:12s} n={n} {part:4s} scored={r['items_scored']} too_short={r['too_short']} "
                      f"any={r['with_any_overlap']} >=0.5:{r['ge_0.5']} >=0.8:{r['ge_0.8']} "
                      f"max={r['max_fraction']} mean={r['mean_fraction']}")


if __name__ == "__main__":
    main()
