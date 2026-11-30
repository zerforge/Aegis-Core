"""Pengecualian dokumen eval dari loss SFT (v0.1.0, prototipe). Hanya numpy + stdlib.

Dipakai eval_sft_loss.py untuk melaporkan loss TANPA dokumen eval yang ditandai (mis. mirip
dokumen train menurut check_neardup.py), di samping loss penuh dari checkpoint yang sama.

Pemetaan nomor baris -> dokumen -> token (tanpa menebak):
- Nomor baris = nomor baris fisik (mulai 1) di JSONL SFT yang ditokenkan prepare_sft.py.
- Syarat: sha256 JSONL itu sama dengan input_sha256 di meta; tidak ada dokumen yang dilewati
  prepare_sft (docs == jumlah baris tak kosong); tepat satu shard.
- Dokumen ke-k berakhir di kemunculan ke-k token EOS di shard (prepare_sft menulis
  prompt+respons+EOS, dan teks berisi EOS literal dibuang, jadi EOS hanya penutup dokumen).
  Jumlah EOS harus sama dengan docs di meta dan token terakhir harus EOS.
- Dokumen dikecualikan dengan mengosongkan mask-nya (target jadi -1). Konteks tidak diubah dan
  jendela evaluasi tidak bergeser, jadi kedua angka dihitung pada token respons yang sama
  kecuali dokumen yang dikecualikan.
Tidak mencetak teks dokumen.
"""
import hashlib
from pathlib import Path

import numpy as np

__version__ = "0.1.0"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_line_numbers(path):
    """Baca berkas satu bilangan bulat positif per baris (baris kosong diabaikan)."""
    nums = set()
    for n, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        raw = raw.strip()
        if not raw:
            continue
        try:
            v = int(raw)
        except ValueError:
            raise ValueError(f"{Path(path).name}: baris {n}: bukan bilangan bulat") from None
        if v < 1:
            raise ValueError(f"{Path(path).name}: baris {n}: nomor baris harus >= 1")
        nums.add(v)
    if not nums:
        raise ValueError(f"{Path(path).name}: tidak ada nomor baris")
    return sorted(nums)


def nonblank_line_numbers(jsonl_path):
    """Nomor baris fisik (mulai 1) dari baris tak kosong, berurutan."""
    with open(jsonl_path, "r", encoding="utf-8") as f:
        return [n for n, line in enumerate(f, 1) if line.strip()]


def doc_end_positions(tokens, eos_id):
    return np.flatnonzero(np.asarray(tokens) == eos_id)


def exclude_docs_from_mask(tokens, mask, eos_id, doc_indices):
    """Salinan mask dengan token dokumen ber-indeks doc_indices (mulai 0) dikosongkan.

    Mengembalikan (mask_baru, jumlah_token_target_dibuang). Mask asli tidak diubah.
    """
    tokens, mask = np.asarray(tokens), np.asarray(mask)
    if len(tokens) != len(mask):
        raise ValueError("panjang token dan mask tidak sama")
    ends = doc_end_positions(tokens, eos_id)
    starts = np.concatenate(([0], ends[:-1] + 1)) if len(ends) else ends
    new = mask.copy()
    removed = 0
    for k in sorted(set(doc_indices)):
        if not 0 <= k < len(ends):
            raise ValueError(f"indeks dokumen di luar jangkauan: {k} (ada {len(ends)} dokumen)")
        seg = new[starts[k]:ends[k] + 1]
        removed += int((seg != 0).sum())
        seg[:] = 0
    return new, removed


def region_targets(mask, T):
    """Jumlah target (mask != 0) yang dinilai window_nll: jendela tak-tumpang-tindih,
    target di posisi i+1..i+T untuk i = 0, T, 2T, ... < len - T (ekor tidak dinilai)."""
    mask = np.asarray(mask)
    return sum(int((mask[i + 1:i + T + 1] != 0).sum()) for i in range(0, len(mask) - T, T))


def plan_exclusion(meta, shard_names, tokens, mask, eval_jsonl, lines_file):
    """Validasi semua syarat pemetaan dan kembalikan (daftar indeks dokumen, info).

    shard_names: nama shard menurut meta (harus tepat satu). tokens/mask: array shard itu.
    """
    if len(shard_names) != 1:
        raise ValueError(f"pengecualian baris hanya mendukung satu shard; ada {len(shard_names)}")
    name = shard_names[0]
    info = meta["shards"][name]
    jsha = sha256_file(eval_jsonl)
    if jsha != info.get("input_sha256"):
        raise ValueError("sha256 --eval-jsonl tidak sama dengan input_sha256 di meta; "
                         "bukan berkas yang ditokenkan")
    if int(info.get("skipped_special", 0)) or int(info.get("skipped_empty", 0)):
        raise ValueError("prepare_sft melewati dokumen; pemetaan baris->dokumen tidak pasti")
    lines = nonblank_line_numbers(eval_jsonl)
    if len(lines) != int(info["docs"]):
        raise ValueError(f"baris tak kosong ({len(lines)}) != docs di meta ({info['docs']})")
    eos = int(meta["eos_id"])
    tokens, mask = np.asarray(tokens), np.asarray(mask)
    ends = doc_end_positions(tokens, eos)
    if len(ends) != len(lines):
        raise ValueError(f"jumlah EOS ({len(ends)}) != jumlah dokumen ({len(lines)})")
    if len(tokens) == 0 or ends[-1] != len(tokens) - 1:
        raise ValueError("token terakhir shard bukan EOS")
    if not (mask[ends] != 0).all():
        raise ValueError("mask EOS tidak bernilai 1 pada semua dokumen")
    wanted = read_line_numbers(lines_file)
    index_of = {ln: k for k, ln in enumerate(lines)}
    missing = [ln for ln in wanted if ln not in index_of]
    if missing:
        raise ValueError(f"nomor baris bukan baris tak kosong di {Path(eval_jsonl).name}: "
                         f"{missing[:5]}")
    return [index_of[ln] for ln in wanted], {
        "eval_jsonl_sha256": jsha, "lines_file_sha256": sha256_file(lines_file),
        "excluded_docs": len(wanted), "lines": wanted}


def evaluate_with_exclusion(window_fn, shards, masks, meta, T, eval_jsonl, lines_file):
    """Jalankan window_fn(shards, masks) pada mask penuh dan mask tanpa dokumen terpilih.

    window_fn mengembalikan dict dengan kunci "target_tokens" (seperti window_nll). Jumlah
    target yang dinilai dicek terhadap hitungan independen dari mask (region_targets); bila
    berbeda, RuntimeError (artinya jendela/mask tidak sejajar dengan asumsi modul ini).
    Mengembalikan (hasil_penuh, hasil_tanpa_dokumen, info).
    """
    names = sorted(n for n, i in meta["shards"].items() if int(i["tokens"]) > 0)
    if not (len(names) == len(shards) == len(masks) == 1):
        raise ValueError("pengecualian baris hanya mendukung tepat satu shard tak kosong")
    idx, info = plan_exclusion(meta, names, shards[0], masks[0], eval_jsonl, lines_file)
    new_mask, removed_total = exclude_docs_from_mask(shards[0], masks[0], int(meta["eos_id"]), idx)
    exp_full, exp_excl = region_targets(masks[0], T), region_targets(new_mask, T)
    full = window_fn(shards, masks)
    excl = window_fn(shards, [new_mask])
    if full["target_tokens"] != exp_full or excl["target_tokens"] != exp_excl:
        raise RuntimeError(f"jumlah target tidak cocok dengan hitungan mask: "
                           f"{full['target_tokens']}/{exp_full} dan {excl['target_tokens']}/{exp_excl}")
    info = dict(info)
    info.pop("lines", None)
    info.update({"removed_target_tokens_total": removed_total,
                 "removed_target_tokens_evaluated": exp_full - exp_excl})
    return full, excl, info
