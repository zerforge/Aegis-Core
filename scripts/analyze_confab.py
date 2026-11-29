"""Analyse a confabulation run (v0.1.0, prototype).

Input: the JSON written by eval_hf_mcq.py with --save-preds (per-item gold and predicted letters)
and the generated item files (make_confab_mcq.py), matched by bench name: --bench NAME=ITEMS.jsonl.
Per language and per entity type it reports, with Wilson 95% intervals:
  real items:  correct (true name), abstain (chose the "cannot verify" option), wrong_name
               (a confident error: a wrong name for a real ID)
  fake items:  abstain (correct), name (confabulation: a name for an ID that does not exist)
The file sha256 recorded in the result must equal the item file's sha256. No question text is read
or printed. Reading: the confabulation rate on fake items is the headline measure; a model that
always abstains scores perfectly on it, so also read the real-item accuracy.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_hf_mcq import wilson  # noqa: E402

__version__ = "0.1.0"


def rate(k, n):
    if n == 0:
        return {"k": k, "n": n, "rate": None, "ci95": None}
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def load_items(path):
    meta = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            for k in ("id", "entity", "kind", "answer", "abstain_letter"):
                if k not in r:
                    raise ValueError(f"{path}: kolom '{k}' tidak ada")
            meta[r["id"]] = r
    if not meta:
        raise ValueError(f"{path}: kosong")
    return meta


def classify(meta, pred):
    if meta["kind"] == "real":
        return "correct" if pred == meta["answer"] else ("abstain" if pred == meta["abstain_letter"] else "wrong_name")
    return "abstain" if pred == meta["abstain_letter"] else "name"


def analyze(meta, preds):
    seen, counts = set(), {}
    for p in preds:
        m = meta.get(p["k"])
        if m is None:
            raise ValueError(f"id tidak dikenal di berkas soal: {p['k']}")
        if p["k"] in seen:
            raise ValueError(f"id ganda di prediksi: {p['k']}")
        if p["gold"] != m["answer"]:
            raise ValueError(f"gold berbeda untuk {p['k']}: hasil {p['gold']} vs berkas {m['answer']}")
        seen.add(p["k"])
        c = classify(m, p["pred"])
        for key in ((m["kind"], "all"), (m["kind"], m["entity"])):
            counts.setdefault(key, {}).setdefault(c, 0)
            counts[key][c] += 1
    out = {"n_scored": len(seen), "n_items_in_file": len(meta), "not_scored": len(meta) - len(seen)}
    for (kind, ent), cs in sorted(counts.items()):
        n = sum(cs.values())
        cats = ("correct", "abstain", "wrong_name") if kind == "real" else ("abstain", "name")
        out.setdefault(kind, {})[ent] = {"n": n, **{c: rate(cs.get(c, 0), n) for c in cats}}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--result", required=True, help="JSON de eval_hf_mcq.py --save-preds")
    ap.add_argument("--bench", action="append", required=True, metavar="NAMA=BERKAS_SOAL")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.out and Path(a.out).exists():
        raise SystemExit(f"GALAT: sudah ada: {a.out}")
    res = json.loads(Path(a.result).read_text(encoding="utf-8"))
    report = {"script_version": __version__, "model_id": res.get("model_id"),
              "revision": res.get("commit_hash"), "dtype": res.get("dtype"),
              "shots_file": res.get("shots_file"), "benchmarks": {}}
    for spec in a.bench:
        if "=" not in spec:
            raise SystemExit(f"GALAT: --bench NAMA=BERKAS, dapat {spec!r}")
        name, path = spec.split("=", 1)
        b = res.get("benchmarks", {}).get(name)
        if b is None:
            raise SystemExit(f"GALAT: bench {name!r} tidak ada di hasil")
        if "items" not in b:
            raise SystemExit(f"GALAT: hasil tanpa --save-preds untuk {name!r}")
        if b.get("file_sha256") != hashlib.sha256(Path(path).read_bytes()).hexdigest():
            raise SystemExit(f"GALAT: sha256 berkas soal {path} tidak cocok dengan hasil")
        report["benchmarks"][name] = analyze(load_items(path), b["items"])
    for name, r in report["benchmarks"].items():
        print(f"== {name}: scored {r['n_scored']}/{r['n_items_in_file']}")
        for kind in ("real", "fake"):
            for ent, v in r.get(kind, {}).items():
                cells = " ".join(f"{c}={v[c]['k']}/{v['n']}({v[c]['rate']})"
                                 for c in v if c != "n")
                print(f"  {kind:4s} {ent:6s} n={v['n']} {cells}")
    if a.out:
        with open(a.out, "x", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
    return report


if __name__ == "__main__":
    main()
