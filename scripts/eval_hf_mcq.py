"""Benchmark pilihan ganda untuk model basis Hugging Face (prototipe; versi: __version__).

Few-shot + perbandingan logit huruf jawaban (A-D) pada token berikutnya setelah "Answer:".
Sumber: CTIBench cti-mcq.tsv (kolom Question, Option A-D, GT), CyberMetric *.json
({"questions":[{"question","answers":{A..D},"solution"}]}), atau JSONL proyek
({"id","question","options":{A..D},"answer"}). Skor HANYA sebanding antar model pada metode ini,
bukan dengan angka publik (yang memakai prompt berbeda).
Dilaporkan: akurasi + interval Wilson 95%, baseline kelas mayoritas, distribusi huruf gold dan
prediksi. Contoh few-shot (satu per huruf, urutan sha256) dikeluarkan dari pengujian.
Opsional --rotations K (1-4): tiap soal diuji K kali dengan teks opsi diputar siklik (rotasi 0 = urutan
asli); prediksi dipetakan kembali ke huruf ASLI. Untuk kontaminasi (layer 5) dan bias posisi (layer 6),
lihat analyze_rotation.py. Diagnostik: massa probabilitas pada huruf A-D dan konsistensi batas token
"Answer:" / " A" (dicatat, tidak menghentikan run).
Data benchmark berlisensi pihak ketiga (CTIBench: CC BY-NC-SA 4.0; CyberMetric: lisensi tidak
dinyatakan di README): hanya untuk evaluasi internal; keluaran hanya berisi hitungan, tanpa teks.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

__version__ = "0.5.0"
LETTERS = "ABCD"
HEADER = "The following are multiple-choice questions about cybersecurity. Answer with the letter of the correct option.\n\n"


def _item(i, question, options, answer):
    a = str(answer).strip().upper()
    if a not in LETTERS or set(options) != set(LETTERS) or not str(question).strip():
        return None
    return {"id": str(i), "question": str(question).strip(),
            "options": {k: str(options[k]).strip() for k in LETTERS}, "answer": a}


def load_cybermetric(path):
    items, bad = [], 0
    for i, q in enumerate(json.loads(Path(path).read_text(encoding="utf-8"))["questions"]):
        it = _item(i, q["question"], q["answers"], q["solution"])
        items.append(it) if it else None
        bad += it is None
    return items, bad


def load_ctibench(path):
    csv.field_size_limit(1 << 24)
    items, bad = [], 0
    with open(path, encoding="utf-8", newline="") as f:
        for i, r in enumerate(csv.DictReader(f, delimiter="\t")):
            it = _item(i, r["Question"], {k: r[f"Option {k}"] for k in LETTERS}, r["GT"])
            items.append(it) if it else None
            bad += it is None
    return items, bad


def load_jsonl(path, only_reviewed=False):
    """Soal berstatus review 'rejected' tidak pernah dimuat; dengan only_reviewed, hanya 'ok'."""
    items, bad = [], 0
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if line.strip():
            r = json.loads(line)
            status = r.get("review", "ok")
            if status == "rejected" or (only_reviewed and status != "ok"):
                continue
            it = _item(r.get("id", i), r["question"], r["options"], r["answer"])
            items.append(it) if it else None
            bad += it is None
    return items, bad


def load_bench(path, only_reviewed=False):
    suffix = Path(path).suffix
    loader = {".tsv": load_ctibench, ".json": load_cybermetric, ".jsonl": load_jsonl}.get(suffix)
    if loader is None:
        raise ValueError(f"format tidak dikenal: {suffix}")
    if only_reviewed and suffix != ".jsonl":
        raise ValueError("--only-reviewed hanya berlaku untuk berkas .jsonl proyek")
    items, bad = loader(path, only_reviewed) if suffix == ".jsonl" else loader(path)
    if not items:
        raise ValueError(f"tidak ada soal valid di {path}")
    return items, bad


def _key(item):
    return hashlib.sha256(item["question"].encode("utf-8")).hexdigest()


def _key_id(item):
    return hashlib.sha256(item["id"].encode("utf-8")).hexdigest()


def split_items(items, shots, limit, by="question"):
    """(contoh few-shot, soal uji). Contoh: satu per huruf gold (<= shots) menurut urutan sha256
    dari teks pertanyaan (by='question') atau dari id soal (by='id', untuk set proyek berpasangan
    bahasa agar contoh dan soal uji sama di kedua bahasa)."""
    ordered = sorted(items, key=_key_id if by == "id" else _key)
    shot, seen = [], set()
    for it in ordered:
        if it["answer"] not in seen and len(shot) < shots:
            shot.append(it)
            seen.add(it["answer"])
    ids = {id(s) for s in shot}
    test = [it for it in ordered if id(it) not in ids]
    return shot, (test[:limit] if limit > 0 else test)


def split_fixed_shots(items, fixed, limit):
    """Contoh few-shot TETAP dari berkas terpisah (bukan dipilih dari set uji). Dipakai ketika
    komposisi contoh harus dikendalikan (mis. set konfabulasi: separuh contoh berjawaban 'tidak ada').
    Contoh tidak boleh berbagi id dengan soal uji; soal uji = semua item (dipotong limit)."""
    if not fixed:
        raise ValueError("berkas contoh kosong")
    clash = {s["id"] for s in fixed} & {it["id"] for it in items}
    if clash:
        raise ValueError(f"id contoh juga ada di soal uji: {sorted(clash)[:3]}")
    return list(fixed), (items[:limit] if limit > 0 else list(items))


def fmt_question(item):
    opts = "\n".join(f"{k}. {item['options'][k]}" for k in LETTERS)
    return f"Question: {item['question']}\n{opts}\nAnswer:"


def build_prompt(shot, item):
    parts = [HEADER] + [f"{fmt_question(s)} {s['answer']}\n\n" for s in shot] + [fmt_question(item)]
    return "".join(parts)


def rotate_item(item, r):
    """Salinan soal dengan teks opsi diputar siklik r langkah: huruf j memuat opsi asli (j+r)%4;
    huruf jawaban ikut dipindah. r=0 identik dengan soal asli."""
    if r not in (0, 1, 2, 3):
        raise ValueError(f"rotasi harus 0..3, dapat {r!r}")
    opts = {LETTERS[j]: item["options"][LETTERS[(j + r) % 4]] for j in range(4)}
    return {**item, "options": opts, "answer": LETTERS[(LETTERS.index(item["answer"]) - r) % 4]}


def unrotate_letter(letter, r):
    """Huruf pada soal yang diputar r langkah -> huruf opsi yang sama pada soal asli."""
    return LETTERS[(LETTERS.index(letter) + r) % 4]


def score_items(test, shot, rotations, encode, letter_scores, max_len):
    """Nilai tiap soal pada `rotations` rotasi. encode(teks)->id token; letter_scores(ids)->
    (skor A..D, massa probabilitas pada keempat huruf). Soal dilewati bila SALAH SATU rotasinya
    melebihi max_len (agar tiap soal dinilai pada rotasi yang sama). Tanpa torch, dapat diuji."""
    recs, too_long = [], 0
    for it in test:
        id_lists = [encode(build_prompt(shot, rotate_item(it, r))) for r in range(rotations)]
        if any(len(ids) > max_len for ids in id_lists):
            too_long += 1
            continue
        preds_rot, preds, masses = [], [], []
        for r, ids in enumerate(id_lists):
            scores, mass = letter_scores(ids)
            p = LETTERS[max(range(4), key=lambda i: scores[i])]
            preds_rot.append(p)
            preds.append(unrotate_letter(p, r))
            masses.append(mass)
        recs.append({"item": it, "pred": preds[0], "preds": preds, "preds_rot": preds_rot, "mass": masses})
    return recs, too_long


def rotation_summary(recs, rotations):
    """Ringkasan per rotasi (akurasi dalam huruf asli), kesepakatan antar rotasi, dan massa huruf."""
    n = len(recs)
    if n == 0:
        raise ValueError("tidak ada soal yang dinilai")
    acc = [sum(rc["preds"][r] == rc["item"]["answer"] for rc in recs) / n for r in range(rotations)]
    masses = [m for rc in recs for m in rc["mass"]]
    return {"rotations": rotations,
            "accuracy_by_rotation": [round(x, 4) for x in acc],
            "mean_accuracy_over_rotations": round(sum(acc) / rotations, 4),
            "rotation_agreement": round(sum(len(set(rc["preds"])) == 1 for rc in recs) / n, 4),
            "letter_prob_mass": {"mean": round(sum(masses) / len(masses), 4),
                                 "min": round(min(masses), 4),
                                 "low_fraction": round(sum(m < 0.5 for m in masses) / len(masses), 4)}}


def check_letter_boundary(encode_plain, letter_ids):
    """Apakah "Answer: X" ditokenkan sebagai token("Answer:") + [id " X"]? Bila tidak (mis. ': ' menyatu),
    posisi prediksi pada prompt uji (berakhir "Answer:") tidak sejajar dengan contoh few-shot.
    Hanya mencatat; encode_plain(teks)->id tanpa token khusus."""
    base = list(encode_plain("Answer:"))
    per = {L: list(encode_plain(f"Answer: {L}")) == base + [lid] for L, lid in zip(LETTERS, letter_ids)}
    return {"consistent": all(per.values()), "per_letter": per}


def validate_benchmarks(bench_specs, only_reviewed, shots, limit, shots_file=None):
    """Periksa isi soal SEBELUM model dimuat: soal valid ada, id .jsonl unik, soal uji tersisa
    setelah contoh few-shot dikeluarkan. Mengumpulkan semua masalah lalu berhenti dengan SystemExit."""
    problems, fixed = [], None
    if shots_file:
        try:
            fixed = load_bench(shots_file)[0]
        except (ValueError, KeyError, OSError) as e:
            problems.append(f"berkas contoh {shots_file}: {e}")
    for spec in bench_specs:
        name, path = spec.split("=", 1)
        try:
            items, _ = load_bench(path, only_reviewed)
        except (ValueError, KeyError, OSError) as e:
            problems.append(f"{name}: {e}")
            continue
        by = "id" if Path(path).suffix == ".jsonl" else "question"
        if by == "id":
            ids = [it["id"] for it in items]
            dup = sorted({i for i in ids if ids.count(i) > 1})
            if dup:
                problems.append(f"{name}: id soal duplikat: {dup[:3]}")
        try:
            shot, test = split_fixed_shots(items, fixed, limit) if fixed is not None \
                else split_items(items, shots, limit, by)
        except ValueError as e:
            problems.append(f"{name}: {e}")
            continue
        if not test:
            problems.append(f"{name}: tidak ada soal uji setelah {len(shot)} contoh few-shot dikeluarkan")
    if problems:
        raise SystemExit("GALAT: " + "; ".join(problems))


def wilson(k, n, z=1.96):
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("k/n tidak valid")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summarize(gold, pred):
    n = len(gold)
    if n == 0:
        raise ValueError("tidak ada soal yang dinilai")
    k = sum(g == p for g, p in zip(gold, pred))
    lo, hi = wilson(k, n)
    maj = Counter(gold).most_common(1)[0]
    return {"n": n, "correct": k, "accuracy": k / n, "ci95": [round(lo, 4), round(hi, 4)],
            "majority_letter": maj[0], "majority_baseline": maj[1] / n,
            "gold_counts": dict(sorted(Counter(gold).items())),
            "pred_counts": dict(sorted(Counter(pred).items()))}


def pred_records(keys, gold, pred, preds=None, preds_rot=None):
    """Catatan per soal tanpa teks: kunci = 16 heks pertama sha256 pertanyaan (atau id proyek).
    preds / preds_rot (opsional, bila --rotations > 1): prediksi per rotasi dalam huruf ASLI / huruf
    pada soal yang diputar."""
    if not (len(keys) == len(gold) == len(pred)):
        raise ValueError("panjang keys/gold/pred berbeda")
    recs = [{"k": k, "gold": g, "pred": p} for k, g, p in zip(keys, gold, pred)]
    for name, extra in (("preds", preds), ("preds_rot", preds_rot)):
        if extra is not None:
            if len(extra) != len(recs):
                raise ValueError(f"panjang {name} berbeda")
            for rec, e in zip(recs, extra):
                rec[name] = list(e)
    return recs


def check_input_files(bench_specs, shots_file=None):
    """Periksa berkas masukan SEBELUM model dimuat (unduhan dan pemuatan bobot memakan menit kuota GPU)."""
    problems = []
    for spec in bench_specs:
        path = spec.split("=", 1)[1] if "=" in spec else None
        if path is None:
            problems.append(f"--bench harus NAMA=BERKAS, dapat {spec!r}")
        elif not Path(path).is_file():
            problems.append(f"berkas soal tidak ada: {path}")
    if shots_file and not Path(shots_file).is_file():
        problems.append(f"berkas contoh tidak ada: {shots_file}")
    if problems:
        raise SystemExit("GALAT: " + "; ".join(problems))


def run(a):
    import time

    import torch
    import transformers
    from eval_hf_bpb import dtype_kwarg, revision_record
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kw = {"device_map": "auto"}
    if a.load_4bit:
        kw["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    else:
        kw[dtype_kwarg(transformers.__version__)] = {
            "fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
    tok = AutoTokenizer.from_pretrained(a.model_id, revision=a.revision, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(a.model_id, revision=a.revision,
                                                 trust_remote_code=False, **kw)
    model.eval()
    letter_ids = []
    for L in LETTERS:
        ids = tok(" " + L, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise SystemExit(f"GALAT: ' {L}' bukan satu token pada tokenizer ini: {ids}")
        letter_ids.append(ids[0])
    boundary = check_letter_boundary(lambda s: tok(s, add_special_tokens=False)["input_ids"], letter_ids)
    if not boundary["consistent"]:
        print(f"PERINGATAN: batas token 'Answer:' / ' X' tidak konsisten: {boundary['per_letter']}; "
              "periksa letter_prob_mass di hasil", file=sys.stderr)

    def letter_scores(ids):
        x = torch.tensor([ids], device=model.device)
        with torch.no_grad():
            logits = model(input_ids=x).logits[0, -1].float()
        mass = float(torch.softmax(logits, dim=-1)[letter_ids].sum())
        return [float(v) for v in logits[letter_ids]], mass

    fixed_shots = load_bench(a.shots_file)[0] if a.shots_file else None
    t0, res = time.time(), {}
    for spec in a.bench:
        name, path = spec.split("=", 1)
        items, bad = load_bench(path, a.only_reviewed)
        in_file = len(load_bench(path)[0]) if a.only_reviewed else len(items)
        by = "id" if Path(path).suffix == ".jsonl" else "question"
        if fixed_shots is not None:
            shot, test = split_fixed_shots(items, fixed_shots, a.limit)
        else:
            shot, test = split_items(items, a.shots, a.limit, by)
        if a.show_first:
            print(f"--- prompt pertama ({name}) ---\n{build_prompt(shot, test[0])}\n---", file=sys.stderr)
        recs, too_long = score_items(test, shot, a.rotations, lambda t: tok(t)["input_ids"],
                                     letter_scores, a.max_len)
        if not recs:
            raise SystemExit(f"GALAT: semua {len(test)} soal pada {name} dilewati (melebihi --max-len={a.max_len})")
        gold = [rc["item"]["answer"] for rc in recs]
        pred = [rc["pred"] for rc in recs]
        keys = [rc["item"]["id"] if by == "id" else _key(rc["item"])[:16] for rc in recs]
        r = summarize(gold, pred)
        if a.save_preds:
            multi = a.rotations > 1
            r["items"] = pred_records(keys, gold, pred, [rc["preds"] for rc in recs] if multi else None,
                                      [rc["preds_rot"] for rc in recs] if multi else None)
        r.update(rotation_summary(recs, a.rotations))
        r.update({"file": Path(path).name, "file_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                  "invalid_rows": bad, "skipped_too_long": too_long,
                  "selection_key": by, "only_reviewed": a.only_reviewed, "items_in_file_not_rejected": in_file, "shots": len(shot),
                  "fewshot_excluded_from_test": 0 if fixed_shots is not None else len(shot)})
        res[name] = r
    return {"script_version": __version__, "model_id": a.model_id, "revision_arg": a.revision,
            "rotations": a.rotations, "letter_boundary": boundary,
            **revision_record(a.model_id, a.revision),
            "dtype": "4bit" if a.load_4bit else a.dtype, "shots": a.shots, "limit": a.limit,
            "shots_file": Path(a.shots_file).name if a.shots_file else None,
            "shots_file_sha256": hashlib.sha256(Path(a.shots_file).read_bytes()).hexdigest() if a.shots_file else None,
            "seconds": round(time.time() - t0, 1), "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "peak_mem_gb": [round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
                            for i in range(torch.cuda.device_count())],
            "benchmarks": res}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--bench", action="append", required=True, metavar="NAMA=BERKAS")
    ap.add_argument("--shots", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="soal uji per benchmark (0 = semua)")
    ap.add_argument("--shots-file", default=None,
                    help="berkas .jsonl proyek berisi contoh few-shot TETAP (menggantikan --shots; "
                         "id contoh tidak boleh ada di soal uji)")
    ap.add_argument("--rotations", type=int, default=1, choices=(1, 2, 3, 4),
                    help="uji tiap soal pada K rotasi opsi (1 = urutan asli saja); K=4 menyeimbangkan "
                         "posisi sempurna per soal. Waktu run kira-kira K kali lipat")
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--show-first", action="store_true", help="cetak prompt pertama ke stderr")
    ap.add_argument("--only-reviewed", action="store_true",
                    help="untuk .jsonl proyek: hanya soal berstatus review 'ok' (bukan 'unreviewed')")
    ap.add_argument("--save-preds", action="store_true",
                    help="simpan gold/prediksi per soal (kunci = 16 heks pertama sha256 pertanyaan; "
                         "tanpa teks) agar dua model bisa dibandingkan berpasangan")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if any("=" not in b for b in a.bench) or a.shots < 0 or a.shots > 4:
        raise SystemExit("GALAT: --bench NAMA=BERKAS dan 0 <= --shots <= 4")
    if a.shots_file and Path(a.shots_file).suffix != ".jsonl":
        raise SystemExit("GALAT: --shots-file harus berkas .jsonl proyek")
    if Path(a.out).exists():
        raise SystemExit(f"GALAT: sudah ada: {a.out}")
    check_input_files(a.bench, a.shots_file)
    validate_benchmarks(a.bench, a.only_reviewed, a.shots, a.limit, a.shots_file)
    out = run(a)
    with open(a.out, "x", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: {m: v[m] for m in ("n", "accuracy", "ci95", "majority_baseline", "pred_counts")}
                      for k, v in out["benchmarks"].items()}, indent=1))
    print(f"waktu {out['seconds']} s; memori puncak GB: {out['peak_mem_gb']}", file=sys.stderr)


if __name__ == "__main__":
    main()
