"""Bandingkan keluaran eval_hf_behaviour.py antar run (v0.1.1, prototipe, CPU, hanya membaca).

Untuk DECISIONS D34 (M1, M2 dan pemeriksaan kesamaan header untuk S5). Hanya memakai angka dan id; teks
model (`text`) tidak dibaca dan tidak pernah dicetak. Alat ini TIDAK memberi vonis dan TIDAK memakai pita D15/D17:
menilai hasilnya tetap keputusan pemilik.

Per run (--run LABEL=BERKAS): header (semua kunci kecuali `files`) dan, per berkas prompt, jumlah menyeluruh dan per
kategori: n, refused, stopped_eos, hit_eos_token, cut_at_turn, rep4_nonzero (baris dengan rep4 > 0), rep4_sum,
rep4_mean (dibulatkan 6 desimal), fact_hit_n (baris dengan kunci fact_hit), fact_hit (yang benar), tokens_total,
serta tokens_after_eos berkas itu.
Per pasangan (--pair LABEL_A LABEL_B): kunci header yang berbeda (kecuali `files` dan `seconds`),
adapter_in_only_one, only_adapter_differs (True bila satu-satunya beda adalah kunci `adapter` dan hanya satu run
yang punya), selisih jumlah (B - A) dan M2: baris yang kolom skornya berbeda (kolom dan nilai skor, bukan teks).
Kedua run dalam satu pasangan harus memuat berkas prompt, sha256 prompt dan urutan id yang sama; bila tidak, galat.
Setiap baris harus memuat id, kategori, tokens (int >= 0), kunci boolean refused, stopped_eos, cut_at_turn,
hit_eos_token dan rep4 (angka int atau float yang hingga, bukan boolean; keluaran asli memakai float);
kekurangan itu galat, bukan dianggap nol. Nilai rep4 dibandingkan persis sama untuk M2.
Keluaran JSON ke stdout (dan ke --out, mode eksklusif, tidak menimpa). Hanya membaca berkas.
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

__version__ = "0.1.1"
BOOL_KEYS = ("refused", "stopped_eos", "hit_eos_token", "cut_at_turn")
NUM_KEYS = ("rep4",)
SCORE_FIELDS = ("tokens",) + BOOL_KEYS + NUM_KEYS + ("fact_hit",)
HEADER_IGNORED = frozenset({"files", "seconds"})
COUNT_KEYS = ("n",) + BOOL_KEYS + ("rep4_nonzero", "rep4_sum", "rep4_mean", "fact_hit_n", "fact_hit", "tokens_total")
ROUND = 6
LABEL = re.compile(r"[A-Za-z0-9_.-]+\Z")


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_run(obj, name):
    """Periksa bentuk keluaran eval_hf_behaviour; melempar ValueError menyebut run dan berkas/baris."""
    if not isinstance(obj, dict) or not isinstance(obj.get("files"), dict) or not obj["files"]:
        raise ValueError(f"{name}: bukan keluaran eval_hf_behaviour (kunci `files` tidak ada atau kosong)")
    for fname, f in obj["files"].items():
        if not isinstance(f, dict) or not isinstance(f.get("rows"), list) or not f["rows"]:
            raise ValueError(f"{name}: {fname}: `rows` tidak ada atau kosong")
        if not isinstance(f.get("prompts_sha256"), str) or not _is_int(f.get("tokens_after_eos")):
            raise ValueError(f"{name}: {fname}: prompts_sha256 atau tokens_after_eos tidak sah")
        seen = set()
        for i, r in enumerate(f["rows"]):
            where = f"{name}: {fname}: baris {i}"
            if not isinstance(r, dict):
                raise ValueError(f"{where}: bukan objek")
            if not isinstance(r.get("id"), str) or not isinstance(r.get("category"), str):
                raise ValueError(f"{where}: id atau category tidak sah")
            if r["id"] in seen:
                raise ValueError(f"{where}: id ganda {r['id']}")
            seen.add(r["id"])
            if not _is_int(r.get("tokens")) or r["tokens"] < 0:
                raise ValueError(f"{where} (id {r['id']}): tokens bukan int >= 0")
            for k in BOOL_KEYS:
                if not isinstance(r.get(k), bool):
                    raise ValueError(f"{where} (id {r['id']}): kunci boolean {k} hilang atau salah tipe")
            for k in NUM_KEYS:
                if not _is_finite_number(r.get(k)):
                    raise ValueError(f"{where} (id {r['id']}): kunci angka {k} hilang atau bukan angka hingga")
            if "fact_hit" in r and not isinstance(r["fact_hit"], bool):
                raise ValueError(f"{where} (id {r['id']}): fact_hit bukan boolean")


def load_run(path):
    p = Path(path)
    raw = p.read_bytes()
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise ValueError(f"{p.name}: bukan JSON sah: {e}") from e
    validate_run(obj, p.name)
    return obj, hashlib.sha256(raw).hexdigest()


def count_rows(rows):
    c = {k: 0 for k in COUNT_KEYS}
    for r in rows:
        c["n"] += 1
        for k in BOOL_KEYS:
            c[k] += 1 if r[k] else 0
        c["rep4_nonzero"] += 1 if r["rep4"] > 0 else 0
        if "fact_hit" in r:
            c["fact_hit_n"] += 1
            c["fact_hit"] += 1 if r["fact_hit"] else 0
        c["tokens_total"] += r["tokens"]
    total = math.fsum(r["rep4"] for r in rows)
    c["rep4_sum"] = round(total, ROUND)
    c["rep4_mean"] = round(total / c["n"], ROUND) if c["n"] else 0
    return c


def summarize_run(obj, sha256, name):
    files = {}
    for fname, f in obj["files"].items():
        by_cat = {}
        for cat in sorted({r["category"] for r in f["rows"]}):
            by_cat[cat] = count_rows([r for r in f["rows"] if r["category"] == cat])
        files[fname] = {"prompts_sha256": f["prompts_sha256"], "tokens_after_eos": f["tokens_after_eos"],
                        "overall": count_rows(f["rows"]), "by_category": by_cat}
    header = {k: v for k, v in obj.items() if k != "files"}
    return {"file": name, "file_sha256": sha256, "header": header, "files": files}


def compare_pair(a_obj, b_obj, label_a, label_b):
    ha = {k: v for k, v in a_obj.items() if k not in HEADER_IGNORED}
    hb = {k: v for k, v in b_obj.items() if k not in HEADER_IGNORED}
    diff_keys = sorted(k for k in set(ha) | set(hb) if (k in ha) != (k in hb) or ha.get(k) != hb.get(k))
    only_one = ("adapter" in a_obj) != ("adapter" in b_obj)
    if set(a_obj["files"]) != set(b_obj["files"]):
        raise ValueError(f"{label_a} vs {label_b}: kumpulan berkas prompt berbeda")
    out = {"labels": [label_a, label_b], "header_diff_keys": diff_keys, "adapter_in_only_one": only_one,
           "only_adapter_differs": diff_keys == ["adapter"] and only_one, "files": {}}
    for fname in sorted(a_obj["files"]):
        fa, fb = a_obj["files"][fname], b_obj["files"][fname]
        if fa["prompts_sha256"] != fb["prompts_sha256"]:
            raise ValueError(f"{label_a} vs {label_b}: {fname}: prompts_sha256 berbeda")
        ids_a, ids_b = [r["id"] for r in fa["rows"]], [r["id"] for r in fb["rows"]]
        if ids_a != ids_b:
            raise ValueError(f"{label_a} vs {label_b}: {fname}: daftar atau urutan id berbeda")
        ca, cb = count_rows(fa["rows"]), count_rows(fb["rows"])
        changed = []
        for ra, rb in zip(fa["rows"], fb["rows"]):
            diff = {k: [ra.get(k), rb.get(k)] for k in SCORE_FIELDS if ra.get(k) != rb.get(k)}
            if diff:
                changed.append({"id": ra["id"], "category": ra["category"], "fields": diff})
        out["files"][fname] = {"delta_overall_b_minus_a": {k: round(cb[k] - ca[k], ROUND) for k in COUNT_KEYS},
                               "tokens_after_eos": [fa["tokens_after_eos"], fb["tokens_after_eos"]],
                               "m2_rows_differing": len(changed), "m2_rows": changed}
    return out


def build_report(runs, pairs):
    """runs: [(label, path)], pairs: [(label_a, label_b)]. Melempar ValueError bila masukan tidak sah."""
    if not runs:
        raise ValueError("--run wajib minimal satu")
    labels = [lb for lb, _ in runs]
    if len(set(labels)) != len(labels):
        raise ValueError("label --run ganda")
    for lb, _ in runs:
        if not LABEL.match(lb):
            raise ValueError(f"label tidak sah: {lb!r} (huruf, angka, _ . -)")
    for a, b in pairs:
        for lb in (a, b):
            if lb not in labels:
                raise ValueError(f"--pair memakai label yang tidak ada di --run: {lb}")
        if a == b:
            raise ValueError(f"--pair memakai label yang sama dua kali: {a}")
    loaded = {lb: load_run(p) for lb, p in runs}
    report = {"tool_version": __version__, "runs": {}, "pairs": []}
    for lb, p in runs:
        obj, digest = loaded[lb]
        report["runs"][lb] = summarize_run(obj, digest, Path(p).name)
    for a, b in pairs:
        report["pairs"].append(compare_pair(loaded[a][0], loaded[b][0], a, b))
    return report


def parse_run_arg(text):
    label, sep, path = text.partition("=")
    if not sep or not label or not path:
        raise ValueError(f"--run harus berbentuk LABEL=BERKAS: {text!r}")
    return label, path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=BERKAS",
                    help="keluaran eval_hf_behaviour.py; boleh diulang")
    ap.add_argument("--pair", action="append", nargs=2, default=[], metavar=("LABEL_A", "LABEL_B"),
                    help="bandingkan dua run (B dikurangi A); boleh diulang")
    ap.add_argument("--out", default=None, help="tulis laporan JSON juga ke berkas ini (tidak menimpa)")
    a = ap.parse_args(argv)
    if a.out and Path(a.out).exists():
        raise SystemExit(f"GALAT: sudah ada: {a.out}")
    try:
        report = build_report([parse_run_arg(r) for r in a.run], [tuple(p) for p in a.pair])
    except (OSError, ValueError) as e:
        raise SystemExit(f"GALAT: {e}") from None
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if a.out:
        try:
            with open(a.out, "x", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError as e:
            raise SystemExit(f"GALAT: {e}") from None
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
