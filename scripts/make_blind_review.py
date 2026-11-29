"""Buat lembar penilaian buta dari dua keluaran eval_hf_generate.py (v0.1.0).

Masukan: dua JSON pembangkitan (model berbeda, prompt identik) dan satu seed. Keluaran di --out-dir:
review_sheet.md (tanpa nama model; teks diberi label X/Y per prompt, tepat separuh prompt ditukar),
scores_template.csv (id,which,fluency,accuracy,language,notes) dan blind_key.json (KUNCI: jangan
dibuka penilai sebelum skor selesai). Dengan seed dan berkas yang sama kunci dapat dibuat ulang
persis. Skrip tidak mencetak nama model.
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

__version__ = "0.1.0"
CRITERIA = ("fluency", "accuracy", "language")
CSV_COLUMNS = ("id", "which") + CRITERIA + ("notes",)
SAME_FIELDS = ("prompts_sha256", "decoding", "dtype")


def load_gen(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    for k in ("model_id", "outputs", "prompts_sha256", "decoding"):
        if k not in d:
            raise ValueError(f"{path}: kolom '{k}' tidak ada")
    ids = [o["id"] for o in d["outputs"]]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: id keluaran kosong atau tidak unik")
    return d


def check_pair(a, b):
    """Dua pembangkitan harus sebanding: model berbeda, prompt dan decoding identik."""
    if a["model_id"] == b["model_id"] and a.get("revision_arg") == b.get("revision_arg"):
        raise ValueError("kedua berkas berasal dari model+revisi yang sama")
    for k in SAME_FIELDS:
        if a.get(k) != b.get(k):
            raise ValueError(f"'{k}' berbeda antara kedua berkas")
    pa = {o["id"]: o["prompt"] for o in a["outputs"]}
    pb = {o["id"]: o["prompt"] for o in b["outputs"]}
    if pa != pb:
        raise ValueError("id atau teks prompt tidak identik")


def assign_flips(ids, seed):
    """Peta id -> bool (True = teks X berasal dari berkas B). Tepat len//2 bernilai True."""
    ids = sorted(ids)
    flags = [True] * (len(ids) // 2) + [False] * (len(ids) - len(ids) // 2)
    random.Random(seed).shuffle(flags)
    return dict(zip(ids, flags))


def heuristics(d):
    outs = d["outputs"]

    def mean(key):
        v = [o["metrics"][key] for o in outs if o.get("metrics", {}).get(key) is not None]
        return round(sum(v) / len(v), 4) if v else None
    return {"n": len(outs), "cjk_ratio_mean": mean("cjk_ratio"),
            "id_stopword_share_mean": mean("id_stopword_share"),
            "distinct_3gram_ratio_mean": mean("distinct_3gram_ratio"),
            "hit_eos": sum(bool(o.get("hit_eos")) for o in outs),
            "new_tokens_mean": round(sum(o["new_tokens"] for o in outs) / len(outs), 1)}


def fence(text):
    """Blok kode dengan pagar lebih panjang dari barisan backtick mana pun di dalam teks."""
    n = 3
    while "`" * n in text:
        n += 1
    return "`" * n + "\n" + text.rstrip("\n") + "\n" + "`" * n


def build(a, b, seed, files_sha):
    check_pair(a, b)
    ga, gb = {o["id"]: o for o in a["outputs"]}, {o["id"]: o for o in b["outputs"]}
    flips = assign_flips(ga, seed)
    sheet = ["# Lembar penilaian buta: lanjutan teks bahasa Indonesia", "",
             "Nilai SETIAP teks (X dan Y) dengan bilangan bulat 1-5 pada tiga kriteria. Isi `scores_template.csv`.", "",
             "- **fluency**: kelancaran dan kewajaran bahasa (1 = tidak terbaca, 5 = alami).",
             "- **accuracy**: ketepatan isi teknis (1 = salah/menyesatkan, 5 = benar dan relevan).",
             "- **language**: konsistensi bahasa Indonesia (1 = banyak bahasa lain/aksara asing, 5 = sepenuhnya Indonesia).",
             "", "Nilai tiap teks sendiri-sendiri; jangan mencoba menebak model. Teks adalah lanjutan model basis",
             "(bukan model instruksi), jadi bentuk seperti dokumen/tanya-jawab lanjutan itu wajar.", ""]
    rows, key_x = [], {}
    for pid in sorted(ga):
        x, y = (gb[pid], ga[pid]) if flips[pid] else (ga[pid], gb[pid])
        key_x[pid] = "b" if flips[pid] else "a"
        sheet += [f"## {pid}", "", "**Prompt:**", fence(ga[pid]["prompt"]), "",
                  "**Teks X:**", fence(x["text"]), "", "**Teks Y:**", fence(y["text"]), ""]
        rows += [(pid, "X"), (pid, "Y")]
    sheet_text = "\n".join(sheet)
    for g in (a, b):  # cek kebocoran nama model
        if g["model_id"].lower() in sheet_text.lower():
            raise ValueError("nama model muncul di dalam teks lembar; tinjau manual")
    key = {"script_version": __version__, "seed": seed, "input_sha256": files_sha,
           "a": {k: a.get(k) for k in ("model_id", "revision_arg", "commit_hash")},
           "b": {k: b.get(k) for k in ("model_id", "revision_arg", "commit_hash")},
           "x_is": key_x, "heuristics": {"a": heuristics(a), "b": heuristics(b)}}
    return sheet_text, rows, key


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    n = ap.parse_args(argv)
    a, b = load_gen(n.a), load_gen(n.b)
    files_sha = {"a": hashlib.sha256(Path(n.a).read_bytes()).hexdigest(),
                 "b": hashlib.sha256(Path(n.b).read_bytes()).hexdigest()}
    sheet, rows, key = build(a, b, n.seed, files_sha)
    out = Path(n.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    targets = [out / x for x in ("review_sheet.md", "scores_template.csv", "blind_key.json")]
    if any(t.exists() for t in targets):
        raise SystemExit("GALAT: berkas keluaran sudah ada di " + str(out))
    targets[0].write_text(sheet, encoding="utf-8")
    with open(targets[1], "x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        w.writerows([r + ("",) * (len(CSV_COLUMNS) - 2) for r in rows])
    targets[2].write_text(json.dumps(key, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows) // 2} prompt; {len(rows)} baris skor; {key['x_is'] and sum(v == 'b' for v in key['x_is'].values())} ditukar")


if __name__ == "__main__":
    main()
