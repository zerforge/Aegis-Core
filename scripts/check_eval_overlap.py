"""Cek tumpang tindih prompt evaluasi dengan instruksi pelatihan (v0.1.0, prototipe, CPU, hanya membaca).

DECISIONS D34 butir 3: sebelum sesi GPU, setiap prompt evaluasi dibandingkan dengan setiap instruksi pelatihan;
kecocokan dilaporkan ke pemilik, yang memutuskan sebelum run. Alat ini hanya melakukan perbandingan itu.

Dua tingkat kecocokan (hanya teks instruksi pelatihan; respons tidak dibaca untuk perbandingan):
- exact: teks prompt persis sama dengan instruksi.
- normalized: sama setelah NFKC, casefold, spasi berulang dipadatkan, dan tanda " .?!;:" di ujung dibuang.
Satu prompt dilaporkan pada tingkat tertinggi yang kena. BATAS: kemiripan makna (parafrase), potongan kalimat
dan urutan kata yang berbeda TIDAK terdeteksi; tidak ada kecocokan di sini bukan bukti tidak ada kontaminasi.

Keluaran JSON ke stdout (dan ke --out bila diberikan): sha256 dan jumlah baris tiap berkas, lalu daftar
kecocokan (berkas evaluasi, id, kategori, tingkat, jumlah baris latih yang cocok, nama berkas latih). Teks
instruksi dan teks prompt TIDAK dicetak. Alat ini hanya membaca berkas; --out dibuat dengan mode eksklusif
(tidak menimpa). Kode keluar: 0 tanpa kecocokan, 2 ada kecocokan, 1 galat masukan.
"""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_prompts import load_prompts  # noqa: E402
from train_qlora_sft import B2_TRAIN_SHA256, load_pairs, sha256_file  # noqa: E402

__version__ = "0.1.0"
EXIT_OK = 0
EXIT_MATCH = 2
LEVELS = ("exact", "normalized")
_SPACES = re.compile(r"\s+")
_TRAILING = " .?!;:"


def normalize(text):
    """NFKC, casefold, spasi berulang jadi satu, tanda baca penutup dan spasi di ujung dibuang."""
    t = unicodedata.normalize("NFKC", text).casefold()
    t = _SPACES.sub(" ", t).strip()
    return t.rstrip(_TRAILING)


def index_train(pairs):
    """Dua indeks instruksi latih: persis dan ternormalisasi; nilai = daftar nama berkas latih (satu per baris)."""
    exact, norm = {}, {}
    for pr in pairs:
        name = Path(pr["source"]).name
        exact.setdefault(pr["instruction"], []).append(name)
        key = normalize(pr["instruction"])
        if key:  # instruksi yang hanya tanda baca tidak dipakai untuk kecocokan ternormalisasi
            norm.setdefault(key, []).append(name)
    return exact, norm


def find_matches(prompt_rows, exact, norm):
    """prompt_rows: baris dari load_prompts. Mengembalikan daftar kecocokan (tingkat tertinggi per prompt)."""
    found = []
    for r in prompt_rows:
        text = r["prompt"]
        hit = exact.get(text)
        level = "exact"
        if hit is None:
            hit = norm.get(normalize(text))
            level = "normalized"
        if hit:
            found.append({"id": r["id"], "category": r["category"], "level": level,
                          "train_rows": len(hit), "train_files": sorted(set(hit))})
    return found


def check(train_paths, prompt_paths):
    """Bangun laporan. Melempar ValueError bila masukan tidak sah."""
    for kind, paths in (("--train", train_paths), ("--prompts", prompt_paths)):
        if not paths:
            raise ValueError(f"{kind} wajib minimal satu berkas")
        names = [Path(p).name for p in paths]
        if len(set(names)) != len(names):
            raise ValueError(f"nama berkas ganda di {kind}")
    pairs = load_pairs(train_paths)
    exact, norm = index_train(pairs)
    report = {"tool_version": __version__, "normalization": "NFKC+casefold+spasi+tanda ujung ' .?!;:'",
              "train_files": {}, "prompt_files": {}, "matches": []}
    for p in train_paths:
        digest = sha256_file(p)
        report["train_files"][Path(p).name] = {
            "sha256": digest, "rows": sum(1 for pr in pairs if pr["source"] == str(p)),
            "is_b2_train_file": digest == B2_TRAIN_SHA256}
    for p in prompt_paths:
        rows = load_prompts(p)
        name = Path(p).name
        report["prompt_files"][name] = {"sha256": sha256_file(p), "rows": len(rows)}
        for m in find_matches(rows, exact, norm):
            report["matches"].append({"file": name, **m})
    report["match_count"] = len(report["matches"])
    report["match_counts_by_level"] = {lv: sum(1 for m in report["matches"] if m["level"] == lv) for lv in LEVELS}
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", action="append", required=True, help="JSONL pelatihan Track A; boleh diulang")
    ap.add_argument("--prompts", action="append", required=True, help="JSONL prompt evaluasi; boleh diulang")
    ap.add_argument("--out", default=None, help="tulis laporan JSON juga ke berkas ini (tidak menimpa)")
    a = ap.parse_args(argv)
    if a.out and Path(a.out).exists():
        raise SystemExit(f"GALAT: sudah ada: {a.out}")
    try:
        report = check(a.train, a.prompts)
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
    return EXIT_MATCH if report["match_count"] else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
