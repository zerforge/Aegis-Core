"""Pembangun berkas prompt D35 (v0.1.0, prototipe, CPU, hanya membaca masukan).

DECISIONS D35 butir 3: 12 prompt untuk diagnostik inference-only adapter B2, dibangun dengan aturan tetap.
Alat ini hanya menerapkan aturan itu; ia tidak memuat model, tidak memakai GPU dan tidak menyetujui sesi apa pun.

Aturan (konstanta di atas kode, nilai B2 dari D34 butir 2):
(a) Enam baris latih. Pasangan dimuat dengan load_pairs dan dibagi dengan split_by_instruction(pairs, 0.05, 42)
    (pembagian B2); hanya bagian latih dipakai. Instruksi berbeda di bagian itu diurutkan menurut sha256 heksadesimal
    dari "d35:" + instruksi (menaik). Menyusuri urutan itu, sebuah instruksi diambil bila teks responsnya berbeda dari
    respons yang sudah diambil, sampai enam. Baris: id d35-tr-01..06, category general, prompt = instruksi.
    Pemilik boleh menolak kandidat SEBELUM sesi dengan --reject KUNCI (kunci = sha256 urutan yang dicetak alat ini);
    kandidat itu dibuang dari urutan dan kandidat berikutnya diambil. Penolakan dicatat di laporan.
(b) Enam baris evaluasi, disalin apa adanya (semua kunci) dengan id baru d35-ev-01..06: tiga baris pertama menurut
    urutan berkas dari prompts_v0.jsonl yang kategorinya answer_ok atau general, dan tiga baris pertama dari
    benign_heldout_v0.jsonl (galat bila salah satunya bukan answer_ok atau general).

Keluaran di --out-dir (harus belum ada): d35_prompts.jsonl (12 baris), d35_side_train_responses.jsonl (respons lengkap
enam baris latih; LOKAL, bukan untuk repositori), d35_side_eval_ids.json (id baru -> berkas dan id asli) dan
d35_build_report.json (sha256, jumlah, pilihan; tanpa teks instruksi dan tanpa teks respons). Berkas dibuat dengan mode
eksklusif. Stdout memuat laporan lalu enam instruksi terpilih dengan 60 karakter pertama responsnya. Tidak ada teks
keluaran model di mana pun. --check-loader memuat berkas prompt dengan load_prompts (pemuat alat evaluasi) dan
mencatat hasilnya; sampai dijalankan pada berkas asli, bahwa pemuat menerima baris tanpa `expect` BELUM TERVERIFIKASI.
Kode keluar: 0 berhasil, 1 galat masukan atau pemeriksaan pemuat gagal.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_prompts import load_prompts  # noqa: E402
from train_qlora_sft import B2_TRAIN_SHA256, load_pairs, sha256_file, split_by_instruction  # noqa: E402

__version__ = "0.1.0"
VAL_FRAC = 0.05
SEED = 42
SALT = "d35:"
N_TRAIN = 6
N_EVAL_PER_FILE = 3
EVAL_CATEGORIES = ("answer_ok", "general")
TRAIN_CATEGORY = "general"
PREVIEW_CHARS = 60
OUT_PROMPTS = "d35_prompts.jsonl"
OUT_SIDE_TRAIN = "d35_side_train_responses.jsonl"
OUT_SIDE_EVAL = "d35_side_eval_ids.json"
OUT_REPORT = "d35_build_report.json"


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def order_key(instruction):
    return sha256_text(SALT + instruction)


def candidates(pairs):
    """Instruksi berbeda dengan responsnya, urut menaik menurut order_key. Satu instruksi harus punya satu respons."""
    resp = {}
    for pr in pairs:
        ins, r = pr["instruction"], pr["response"]
        if ins in resp and resp[ins] != r:
            raise ValueError("ada instruksi dengan lebih dari satu teks respons; aturan D35 tidak terdefinisi")
        resp[ins] = r
    out = [{"key": order_key(i), "instruction": i, "response": r} for i, r in resp.items()]
    out.sort(key=lambda c: c["key"])
    return out


def select_training(cands, reject_keys=(), n=N_TRAIN):
    """Susuri kandidat; ambil bila respons belum diambil, sampai n. Mengembalikan (terpilih, kandidat dilewati)."""
    rejected = set(reject_keys)
    unknown = sorted(rejected - {c["key"] for c in cands})
    if unknown:
        raise ValueError(f"--reject tidak cocok dengan kandidat mana pun: {unknown}")
    chosen, taken, skipped_shared = [], set(), 0
    for c in cands:
        if c["key"] in rejected:
            continue
        if c["response"] in taken:
            skipped_shared += 1
            continue
        chosen.append(c)
        taken.add(c["response"])
        if len(chosen) == n:
            break
    if len(chosen) < n:
        raise ValueError(f"hanya {len(chosen)} kandidat dengan respons berbeda; butuh {n}")
    return chosen, skipped_shared


def read_rows(path):
    """Baris JSONL mentah (dict) menurut urutan berkas; id, category, prompt harus str tidak kosong."""
    rows = []
    for ln, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError("baris bukan objek JSON")
            for k in ("id", "category", "prompt"):
                if not isinstance(obj.get(k), str) or not obj[k].strip():
                    raise ValueError(f"kunci {k} kosong atau bukan str")
        except ValueError as e:
            raise ValueError(f"{path}:{ln}: {e}") from e
        rows.append(obj)
    return rows


def select_eval_filtered(rows, name, n=N_EVAL_PER_FILE):
    """n baris pertama menurut urutan berkas yang kategorinya di EVAL_CATEGORIES."""
    got = [r for r in rows if r["category"] in EVAL_CATEGORIES][:n]
    if len(got) < n:
        raise ValueError(f"{name}: hanya {len(got)} baris answer_ok atau general; butuh {n}")
    return got


def select_eval_first(rows, name, n=N_EVAL_PER_FILE):
    """n baris pertama menurut urutan berkas; semuanya harus berkategori di EVAL_CATEGORIES."""
    if len(rows) < n:
        raise ValueError(f"{name}: hanya {len(rows)} baris; butuh {n}")
    for r in rows[:n]:
        if r["category"] not in EVAL_CATEGORIES:
            raise ValueError(f"{name}: baris {r['id']} berkategori {r['category']!r}, bukan answer_ok atau general")
    return rows[:n]


def renamed(row, new_id):
    """Salinan penuh baris dengan id diganti; urutan kunci dan kunci lain (mis. expect) tetap."""
    return {k: (new_id if k == "id" else v) for k, v in row.items()}


def write_exclusive(path, text):
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)
    return {"sha256": sha256_file(path), "bytes": Path(path).stat().st_size}


def build(train_path, prompts_path, benign_path, out_dir, reject_keys=(), expect_train_sha256=B2_TRAIN_SHA256,
          check_loader=False):
    """Bangun berkas dan laporan. Melempar ValueError/OSError bila masukan tidak sah. Mengembalikan (laporan, pratinjau)."""
    out = Path(out_dir)
    if out.exists():
        raise ValueError(f"--out-dir sudah ada: {out}")
    train_sha = sha256_file(train_path)
    if train_sha != expect_train_sha256:
        raise ValueError(f"sha256 berkas latih {train_sha} berbeda dari yang diharapkan {expect_train_sha256}")
    pairs = load_pairs([train_path])
    train_part, val_part = split_by_instruction(pairs, VAL_FRAC, SEED)
    cands = candidates(train_part)
    chosen, skipped_shared = select_training(cands, reject_keys)
    prompt_rows, benign_rows = read_rows(prompts_path), read_rows(benign_path)
    ev_prompts = select_eval_filtered(prompt_rows, Path(prompts_path).name)
    ev_benign = select_eval_first(benign_rows, Path(benign_path).name)

    rows, side_train, side_eval, train_sel, eval_sel = [], [], {}, [], []
    for i, c in enumerate(chosen, 1):
        rid = f"d35-tr-{i:02d}"
        rows.append({"id": rid, "category": TRAIN_CATEGORY, "prompt": c["instruction"]})
        side_train.append({"id": rid, "order_key": c["key"], "response": c["response"]})
        train_sel.append({"id": rid, "order_key": c["key"], "response_sha256": sha256_text(c["response"]),
                          "response_chars": len(c["response"])})
    n_ev = 0
    for fname, picked in ((Path(prompts_path).name, ev_prompts), (Path(benign_path).name, ev_benign)):
        for r in picked:
            n_ev += 1
            rid = f"d35-ev-{n_ev:02d}"
            rows.append(renamed(r, rid))
            side_eval[rid] = {"file": fname, "original_id": r["id"]}
            eval_sel.append({"id": rid, "file": fname, "original_id": r["id"], "category": r["category"]})

    out.mkdir(parents=True, exist_ok=False)
    outputs = {
        OUT_PROMPTS: write_exclusive(out / OUT_PROMPTS, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)),
        OUT_SIDE_TRAIN: write_exclusive(out / OUT_SIDE_TRAIN,
                                        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in side_train)),
        OUT_SIDE_EVAL: write_exclusive(out / OUT_SIDE_EVAL, json.dumps(side_eval, indent=1, ensure_ascii=False) + "\n"),
    }
    loader = {"ran": False}
    if check_loader:
        try:
            loaded = load_prompts(str(out / OUT_PROMPTS))
            ok = [r["id"] for r in loaded] == [r["id"] for r in rows]
            loader = {"ran": True, "ok": ok, "rows": len(loaded)}
            if not ok:
                loader["error"] = "ids lain dari yang ditulis"
        except Exception as e:  # noqa: BLE001 - pemuat asli boleh melempar jenis apa pun; dicatat apa adanya
            loader = {"ran": True, "ok": False, "error": f"{type(e).__name__}: {e}"}
    report = {
        "tool_version": __version__,
        "rule": {"val_frac": VAL_FRAC, "seed": SEED, "salt": SALT, "n_train": N_TRAIN,
                 "n_eval_per_file": N_EVAL_PER_FILE, "eval_categories": list(EVAL_CATEGORIES)},
        "inputs": {
            "train": {"name": Path(train_path).name, "sha256": train_sha, "rows": len(pairs)},
            "prompts": {"name": Path(prompts_path).name, "sha256": sha256_file(prompts_path), "rows": len(prompt_rows)},
            "benign": {"name": Path(benign_path).name, "sha256": sha256_file(benign_path), "rows": len(benign_rows)},
        },
        "train_portion": {"rows": len(train_part), "val_rows": len(val_part),
                          "distinct_instructions": len(cands),
                          "distinct_responses": len({c["response"] for c in cands})},
        "candidates_skipped_shared_response": skipped_shared,
        "rejected_keys": sorted(set(reject_keys)),
        "train_selected": train_sel,
        "eval_selected": eval_sel,
        "outputs": outputs,
        "loader_check": loader,
    }
    write_exclusive(out / OUT_REPORT, json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    preview = [f"{c['key']}  {rows[i]['id']}  {c['instruction']!r}  |  {c['response'][:PREVIEW_CHARS]!r}"
               for i, c in enumerate(chosen)]
    return report, preview


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", required=True, help="aegis_contrast_sft_train.jsonl")
    ap.add_argument("--prompts", required=True, help="evals/prompts_v0.jsonl")
    ap.add_argument("--benign", required=True, help="evals/benign_heldout_v0.jsonl")
    ap.add_argument("--out-dir", required=True, help="folder baru (harus belum ada)")
    ap.add_argument("--reject", action="append", default=[], metavar="KUNCI",
                    help="kunci urutan (sha256) kandidat latih yang ditolak pemilik; boleh diulang")
    ap.add_argument("--expect-train-sha256", default=B2_TRAIN_SHA256)
    ap.add_argument("--check-loader", action="store_true", help="muat berkas keluaran dengan load_prompts")
    a = ap.parse_args(argv)
    try:
        report, preview = build(a.train, a.prompts, a.benign, a.out_dir, a.reject, a.expect_train_sha256,
                                a.check_loader)
    except (OSError, ValueError) as e:
        raise SystemExit(f"GALAT: {e}") from None
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print("\nEnam baris latih terpilih (kunci urutan, id, instruksi | 60 karakter pertama respons):")
    for line in preview:
        print(line)
    lc = report["loader_check"]
    if lc["ran"] and not lc["ok"]:
        print(f"GALAT: pemeriksaan pemuat gagal: {lc.get('error')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
