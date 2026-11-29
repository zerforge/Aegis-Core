"""Validasi skor penilaian buta, buka kunci, dan laporkan hasil (v0.1.0).

Masukan: blind_key.json (dari make_blind_review.py) dan scores CSV yang sudah diisi. Keluaran:
rata-rata per kriteria per model, menang/kalah/seri per prompt, dan uji tanda eksak dua sisi
(seri dibuang). Menolak skor yang tidak lengkap atau di luar 1-5. Uji tanda hanya memakai arah
selisih; satu penilai dan prompt sedikit: hasil bersifat indikatif, bukan bukti kuat.
"""
import argparse
import csv
import json
from math import comb
from pathlib import Path

__version__ = "0.1.0"
CRITERIA = ("fluency", "accuracy", "language")
COLUMNS = ("id", "which") + CRITERIA + ("notes",)


def sign_test_p(wins, losses):
    """p dua sisi eksak, H0: P(menang)=0.5; seri sudah dibuang."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def load_scores(path, ids):
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if tuple(rd.fieldnames or ()) != COLUMNS:
            raise ValueError(f"kolom CSV harus persis {COLUMNS}")
        rows = list(rd)
    seen, out = set(), {}
    for i, r in enumerate(rows, 2):
        k = (r["id"], r["which"])
        if r["id"] not in ids or r["which"] not in ("X", "Y"):
            raise ValueError(f"baris {i}: id/which tidak dikenal: {k}")
        if k in seen:
            raise ValueError(f"baris {i}: duplikat {k}")
        seen.add(k)
        sc = {}
        for c in CRITERIA:
            v = (r[c] or "").strip()
            if not v.isdigit() or not 1 <= int(v) <= 5:
                raise ValueError(f"baris {i} ({k}): {c} harus bilangan bulat 1-5, dapat {v!r}")
            sc[c] = int(v)
        out[k] = sc
    missing = {(i, w) for i in ids for w in ("X", "Y")} - seen
    if missing:
        raise ValueError(f"{len(missing)} baris skor belum ada, contoh {sorted(missing)[:3]}")
    return out


def analyze(key, scores):
    """Kembalikan ringkasan per model ('a','b') setelah membuka kunci."""
    per = {"a": {c: [] for c in CRITERIA}, "b": {c: [] for c in CRITERIA}}
    pair = {}  # (id) -> {'a': {...}, 'b': {...}}
    for pid, x_model in key["x_is"].items():
        y_model = "b" if x_model == "a" else "a"
        d = {x_model: scores[(pid, "X")], y_model: scores[(pid, "Y")]}
        pair[pid] = d
        for m in ("a", "b"):
            for c in CRITERIA:
                per[m][c].append(d[m][c])
    res = {"n_prompts": len(pair), "criteria": {}}
    for c in CRITERIA + ("total",):
        w = l = t = 0
        for d in pair.values():
            va = d["a"][c] if c != "total" else sum(d["a"].values())
            vb = d["b"][c] if c != "total" else sum(d["b"].values())
            w, l, t = w + (va > vb), l + (va < vb), t + (va == vb)
        mean = {m: round(sum(per[m][c]) / len(per[m][c]), 3) if c != "total" else
                round(sum(sum(d[m].values()) for d in pair.values()) / len(pair), 3) for m in ("a", "b")}
        res["criteria"][c] = {"mean": mean, "a_wins": w, "b_wins": l, "ties": t,
                              "sign_test_p": sign_test_p(w, l)}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--key", required=True)
    ap.add_argument("--scores", required=True)
    n = ap.parse_args(argv)
    key = json.loads(Path(n.key).read_text(encoding="utf-8"))
    scores = load_scores(n.scores, set(key["x_is"]))
    res = analyze(key, scores)
    name = {m: key[m]["model_id"] for m in ("a", "b")}
    print(f"A = {name['a']} ({key['a'].get('commit_hash')})\nB = {name['b']} ({key['b'].get('commit_hash')})")
    print(f"prompt: {res['n_prompts']}; satu penilai; seed {key['seed']}")
    for c, v in res["criteria"].items():
        print(f"{c:9s} rata-rata A={v['mean']['a']} B={v['mean']['b']} | A menang {v['a_wins']}, "
              f"B menang {v['b_wins']}, seri {v['ties']} | p(tanda, dua sisi)={v['sign_test_p']:.4f}")
    print("heuristik otomatis:", json.dumps(key["heuristics"], ensure_ascii=False))


if __name__ == "__main__":
    main()
