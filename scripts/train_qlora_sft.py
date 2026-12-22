"""SFT QLoRA untuk Qwen3-8B-Base di Kaggle (v0.3.0, prototipe; training GPU BELUM DIUJI, smoke sudah).

STATUS: Track B. ROADMAP "Training rule": tidak ada training Track B sebelum gerbang Fase 1
terpenuhi. Skrip ini menolak melatih tanpa --confirm-phase1-gate-cleared (pernyataan pemilik,
bukan pemeriksaan otomatis). Tanpa flag itu hanya --dry-run yang jalan (tokenizer + data +
masking, tanpa memuat model, tanpa GPU).
--smoke (disetujui pemilik 2026-12-03, DECISIONS D11): memuat model 4-bit, memasang LoRA, membangun
trainer dan memeriksa satu batch nyata, lalu BERHENTI sebelum trainer.train(): nol langkah optimizer,
tanpa forward/backward, tanpa menyimpan adapter. Butuh GPU dan --confirm-smoke-only-no-training (bukan
flag gerbang: gerbang Fase 1 belum terpenuhi, jadi flag itu tidak boleh dipakai untuk smoke).
--pipeline-check (DECISIONS D33, usulan sampai pemilik menyetujui): uji alur pelatihan, BUKAN training yang
sebenarnya. Menjalankan paling banyak PIPELINE_MAX_STEPS langkah optimizer (default 3) pada pengaturan
asli, menyimpan adapter, lalu mencatat loss per langkah, memori puncak, waktu dan berkas adapter di
pipeline_check_manifest.json. Hanya untuk Qwen3-8B-Base pada revisi ter-pin dan satu berkas data yang
hash-nya diberikan lewat --expect-train-sha256. Butuh --confirm-pipeline-check-d33; tidak boleh digabung
dengan --confirm-phase1-gate-cleared (gerbang Fase 1 belum terpenuhi). Loss beberapa langkah bukan bukti belajar.
--b2-run (DECISIONS D34, ACCEPTED 2026-12-21; satu sesi GPU butuh persetujuan pemilik yang terpisah): SATU
run terbatas, bukan training yang sebenarnya. Mengevaluasi baris validasi, melatih tepat satu epoch, menyimpan
adapter, mengevaluasi baris validasi lagi, lalu mencatat semuanya di b2_run_manifest.json (loss dan grad norm
tiap langkah, kedua validation loss, memori puncak, waktu, berkas adapter). Evaluasi pertama berjalan SEBELUM
training supaya jalur evaluasi yang belum pernah jalan di pustaka asli gagal lebih awal; selama training
evaluasi dan checkpoint mati. Dikunci di kode: model dan revisi bawaan, tepat satu berkas --train dengan
sha256 B2_TRAIN_SHA256, semua argumen latih lain sama dengan bawaan, --epochs 1, dan --confirm-b2-d34.
Tidak boleh digabung dengan --dry-run, --smoke, --pipeline-check atau --confirm-phase1-gate-cleared (gerbang
Fase 1 belum terpenuhi). Hasil satu run bukan bukti kemampuan.
Satu GPU: SFTTrainer (TRL 1.19.0) menolak nn.DataParallel yang dipakai Trainer saat beberapa GPU terlihat.
Pada v0.1.1 skrip memasang CUDA_VISIBLE_DEVICES terlambat (setelah impor pustaka) dan smoke di Kaggle tetap
melihat 2 GPU; yang terbukti jalan adalah menetapkannya dari shell (`CUDA_VISIBLE_DEVICES=0 python ...`).
Sejak v0.1.2 limit_to_one_gpu() dipanggil paling awal di main(), sebelum impor pustaka apa pun; efeknya
pada Kaggle belum diuji tanpa awalan shell.

Metode:
- Basis 4-bit NF4 (bitsandbytes), compute fp16 (T4 tidak punya bf16), adapter LoRA (peft).
- SFTTrainer dari trl. Loss hanya pada respons: label prompt = -100. DataCollatorForCompletionOnlyLM
  tidak dipakai karena tidak ada di dokumentasi TRL v0.25.0 (HF forum: dihapus akhir 2025; versi
  persisnya TIDAK diverifikasi). Gantinya: tokenisasi dan label dibuat di sini (ResponseOnlyCollator,
  diuji di CPU) dan diperiksa lagi pada batch nyata sebelum training.
- Format ChatML ditulis sendiri (bukan chat template tokenizer, supaya tidak bergantung pada
  template yang belum diverifikasi):
      <|im_start|>user\\n{instruksi}<|im_end|>\\n<|im_start|>assistant\\n{respons}<|im_end|>
  Loss mencakup respons dan <|im_end|> penutup. Inferensi HARUS berhenti di <|im_end|>.
- Data masukan: JSONL {"prompt","response"} format Track A ("### User:\\n..\\n### Assistant:\\n").
  Instruksi dipulihkan dari tag Track A lalu dirender ulang sebagai ChatML.
- Validasi dipisah per HASH INSTRUKSI (pasangan berinstruksi sama, mis. hasil --repeat, tidak
  pernah terbelah antara latih dan validasi).
- Tanpa trust_remote_code. Tidak ada pip install di skrip ini. Versi pustaka dicatat di manifest.
- Hiperparameter default adalah USULAN, belum ada instruksi tertulis pemilik yang ditemukan.

Keluaran: adapter LoRA + tokenizer + train_manifest.json di --output-dir (tidak digabung ke basis).
"""
import argparse
import dataclasses
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from format_cyber_sft import ASSISTANT_TAG, USER_TAG  # noqa: E402

__version__ = "0.3.0"

DEFAULT_MODEL = "Qwen/Qwen3-8B-Base"
DEFAULT_REVISION = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"  # pin dari docs/EXPERIMENTS.md
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
ENDOFTEXT = "<|endoftext|>"
IGNORE = -100
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
EXIT_REFUSED = 2
EXIT_DATA = 3
PIPELINE_DEFAULT_STEPS = 3
PIPELINE_MAX_STEPS = 5
# sha256 aegis_contrast_sft_train.jsonl (data D-09), satu-satunya berkas yang diizinkan D34
B2_TRAIN_SHA256 = "6f7b3d5c1290d411fd6cd0e82a0e3c7467f934eeffeafcc1acbdbd386cbb9211"
B2_EPOCHS = 1
B2_EPOCH_TOLERANCE = 1e-3
# Argumen latih yang harus sama dengan bawaan parser pada --b2-run (D34 butir 2); --epochs diperiksa terpisah.
B2_DEFAULT_ARGS = ("system", "max_len", "drop_too_long", "val_frac", "seed", "batch_size", "grad_accum", "lr",
                   "warmup_frac", "lora_r", "lora_alpha", "lora_dropout", "pipeline_steps")


# ---------------------------------------------------------------- data (CPU, tanpa pustaka berat)
def recover_instruction(prompt):
    """Kebalikan format_cyber_sft.render_prompt. Gagal keras bila bentuknya tidak persis."""
    if not isinstance(prompt, str):
        raise ValueError("prompt bukan str")
    suffix = "\n" + ASSISTANT_TAG
    if not (prompt.startswith(USER_TAG) and prompt.endswith(suffix)):
        raise ValueError("prompt tidak berbentuk render_prompt() Track A")
    ins = prompt[len(USER_TAG):len(prompt) - len(suffix)]
    if not ins.strip():
        raise ValueError("instruksi kosong")
    return ins


def render_chatml_prompt(instruction, system=None):
    parts = []
    if system:
        parts.append(f"{IM_START}system\n{system}{IM_END}\n")
    parts.append(f"{IM_START}user\n{instruction}{IM_END}\n{IM_START}assistant\n")
    return "".join(parts)


def render_chatml_completion(response):
    return f"{response}{IM_END}"


def load_pairs(paths):
    """Baca JSONL pasangan Track A. Setiap baris divalidasi; kesalahan menyebut berkas:baris."""
    pairs = []
    for p in paths:
        n_before = len(pairs)
        for ln, line in enumerate(Path(p).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("baris bukan objek JSON")
                resp = obj.get("response")
                if not isinstance(resp, str) or not resp.strip():
                    raise ValueError("response kosong atau bukan str")
                ins = recover_instruction(obj.get("prompt"))
            except ValueError as e:
                raise ValueError(f"{p}:{ln}: {e}") from e
            pairs.append({"instruction": ins, "response": resp, "kind": str(obj.get("kind", "")),
                          "source": str(p)})
        if len(pairs) == n_before:
            raise ValueError(f"tidak ada pasangan di {p}")
    return pairs


def split_by_instruction(pairs, val_frac, seed):
    """Deterministik per hash instruksi: duplikat instruksi selalu satu sisi (tanpa kebocoran)."""
    if not 0.0 <= val_frac < 1.0:
        raise ValueError("val_frac harus di [0, 1)")
    train, val = [], []
    for pr in pairs:
        h = hashlib.sha256(f"{seed}:{pr['instruction']}".encode("utf-8")).hexdigest()
        u = int(h[:8], 16) / 2 ** 32
        (val if u < val_frac else train).append(pr)
    return train, val


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- tokenizer dan masking
def _ids(tokenizer, text):
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def check_special_tokens(tokenizer):
    """<|im_start|>, <|im_end|>, <|endoftext|> harus token tunggal yang ada di vocab; pad != im_end."""
    out = {}
    unk = getattr(tokenizer, "unk_token_id", None)
    for name, tok in (("im_start", IM_START), ("im_end", IM_END), ("endoftext", ENDOFTEXT)):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is None or (unk is not None and tid == unk):
            raise ValueError(f"{tok} tidak ada di vocab tokenizer")
        enc = _ids(tokenizer, tok)
        if enc != [tid]:
            raise ValueError(f"{tok} tidak dikodekan sebagai satu token: {enc} (id vocab {tid})")
        out[name] = tid
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = out["endoftext"]
    if pad == out["im_end"]:
        raise ValueError("pad_token sama dengan <|im_end|>; pilih pad lain (mis. <|endoftext|>)")
    out["pad"] = pad
    return out


def encode_pair(tokenizer, pair, ids, max_len, system=None):
    """-> {'input_ids','labels'}; None bila lebih panjang dari max_len (tidak pernah dipotong)."""
    p_ids = _ids(tokenizer, render_chatml_prompt(pair["instruction"], system))
    c_ids = _ids(tokenizer, render_chatml_completion(pair["response"]))
    if not c_ids or c_ids[-1] != ids["im_end"]:
        raise ValueError("respons tidak berakhir dengan <|im_end|> setelah tokenisasi")
    if len(p_ids) + len(c_ids) > max_len:
        return None
    return {"input_ids": p_ids + c_ids, "labels": [IGNORE] * len(p_ids) + c_ids}


def build_rows(tokenizer, pairs, ids, max_len, system=None, drop_too_long=False):
    rows, dropped = [], 0
    for pr in pairs:
        r = encode_pair(tokenizer, pr, ids, max_len, system)
        if r is None:
            dropped += 1
            continue
        rows.append(r)
    if dropped and not drop_too_long:
        raise ValueError(f"{dropped} pasangan melebihi --max-len {max_len}; naikkan --max-len "
                         "atau pakai --drop-too-long (dicatat di manifest)")
    if not rows:
        raise ValueError("tidak ada baris tersisa setelah tokenisasi")
    return rows, dropped


def check_rows_masking(rows, ids):
    """Setiap baris: label prompt semuanya -100, label respons == input_ids, akhir == <|im_end|>."""
    for i, r in enumerate(rows):
        x, y = r["input_ids"], r["labels"]
        if len(x) != len(y):
            raise ValueError(f"baris {i}: panjang input_ids != labels")
        sup = [j for j, v in enumerate(y) if v != IGNORE]
        if not sup:
            raise ValueError(f"baris {i}: tidak ada token yang disupervisi")
        first = sup[0]
        if sup != list(range(first, len(y))):
            raise ValueError(f"baris {i}: token tersupervisi tidak berupa ekor yang kontigu")
        if any(y[j] != x[j] for j in sup):
            raise ValueError(f"baris {i}: label respons tidak sama dengan input_ids")
        if y[-1] != ids["im_end"]:
            raise ValueError(f"baris {i}: label terakhir bukan <|im_end|>")
        if first == 0:
            raise ValueError(f"baris {i}: prompt ikut disupervisi")
    return True


def boundary_mismatches(tokenizer, pairs, system=None):
    """Berapa pasangan yang tokenisasi gabungan != tokenisasi prompt + tokenisasi respons.
    Hanya dilaporkan (label memakai tokenisasi terpisah, sama dengan prepare_sft.py)."""
    n = 0
    for pr in pairs:
        p = render_chatml_prompt(pr["instruction"], system)
        c = render_chatml_completion(pr["response"])
        if _ids(tokenizer, p + c) != _ids(tokenizer, p) + _ids(tokenizer, c):
            n += 1
    return n


def pad_batch(features, pad_id):
    """Pad kanan. Label -100 pada padding; attention_mask 0 pada padding. Tanpa torch."""
    if not features:
        raise ValueError("batch kosong")
    width = max(len(f["input_ids"]) for f in features)
    ids, lab, att = [], [], []
    for f in features:
        n = len(f["input_ids"])
        if len(f["labels"]) != n:
            raise ValueError("panjang input_ids != labels")
        pad = width - n
        ids.append(list(f["input_ids"]) + [pad_id] * pad)
        lab.append(list(f["labels"]) + [IGNORE] * pad)
        att.append([1] * n + [0] * pad)
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


class ResponseOnlyCollator:
    """Collator milik proyek: loss hanya pada token respons (label sudah dibuat di encode_pair)."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def collate(self, features):
        return pad_batch([{"input_ids": f["input_ids"], "labels": f["labels"]} for f in features],
                         self.pad_id)

    def __call__(self, features):
        import torch
        return {k: torch.tensor(v, dtype=torch.long) for k, v in self.collate(features).items()}


def check_batch_masking(input_ids, labels, attention_mask, ids):
    """Pemeriksaan pada batch NYATA dari dataloader (list bersarang). Gagal keras bila salah."""
    for i, (x, y, a) in enumerate(zip(input_ids, labels, attention_mask)):
        n = sum(a)
        if any(v != IGNORE for v in y[n:]):
            raise ValueError(f"batch[{i}]: padding ikut disupervisi")
        real = list(zip(x[:n], y[:n]))
        sup = [j for j, (_, v) in enumerate(real) if v != IGNORE]
        if not sup:
            raise ValueError(f"batch[{i}]: tidak ada token tersupervisi")
        if real[0][0] != ids["im_start"] or real[0][1] != IGNORE:
            raise ValueError(f"batch[{i}]: token pertama bukan <|im_start|> yang di-mask")
        if any(v != xi for xi, v in (real[j] for j in sup)):
            raise ValueError(f"batch[{i}]: label respons tidak konsisten")
        if y[n - 1] != ids["im_end"]:
            raise ValueError(f"batch[{i}]: label terakhir bukan <|im_end|>")
    return True


def select_config_kwargs(field_names, required, optional):
    """Saring kwargs ke field yang benar-benar ada di SFTConfig versi terpasang.
    required yang tidak ada -> error; optional yang tidak ada -> dibuang dan dikembalikan."""
    missing = [k for k in required if k not in field_names]
    if missing:
        raise ValueError(f"SFTConfig versi ini tidak punya field wajib: {missing}")
    kw = dict(required)
    dropped = []
    for k, v in optional.items():
        if k in field_names:
            kw[k] = v
        else:
            dropped.append(k)
    return kw, dropped


# ---------------------------------------------------------------- training (GPU; tidak diuji di CPU)
def _git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, timeout=10).stdout.strip() or None
    except Exception:
        return None


def limit_to_one_gpu(env=None):
    """Batasi ke satu GPU: tidak diatur -> "0"; daftar -> elemen pertama; kosong dibiarkan (sengaja tanpa GPU).
    Harus dipanggil sebelum pustaka apa pun menginisialisasi CUDA."""
    env = os.environ if env is None else env
    cur = env.get("CUDA_VISIBLE_DEVICES")
    if cur is None:
        env["CUDA_VISIBLE_DEVICES"] = "0"
    else:
        first = cur.split(",")[0].strip()
        if first:
            env["CUDA_VISIBLE_DEVICES"] = first
    return env.get("CUDA_VISIBLE_DEVICES")


def library_versions():
    out = {"python": sys.version.split()[0]}
    for name in ("torch", "transformers", "trl", "peft", "bitsandbytes", "accelerate", "datasets"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "?")
        except Exception as e:  # noqa: BLE001 - dicatat apa adanya
            out[name] = f"TIDAK TERPASANG ({type(e).__name__})"
    return out


def load_tokenizer(model, revision):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, revision=revision, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = ENDOFTEXT
    tok.eos_token = IM_END  # generasi berhenti di akhir giliran asisten
    return tok


def pipeline_refusal(args):
    """Alasan penolakan --pipeline-check (str) atau None bila semua syarat terpenuhi. Hanya memeriksa argumen."""
    if not args.confirm_pipeline_check_d33:
        return "--pipeline-check butuh --confirm-pipeline-check-d33 (DECISIONS D33)."
    if args.dry_run or args.smoke or args.confirm_phase1_gate_cleared:
        return ("--pipeline-check tidak boleh digabung dengan --dry-run, --smoke atau "
                "--confirm-phase1-gate-cleared (gerbang Fase 1 belum terpenuhi).")
    if not 1 <= args.pipeline_steps <= PIPELINE_MAX_STEPS:
        return f"--pipeline-steps harus 1 sampai {PIPELINE_MAX_STEPS}."
    if args.model != DEFAULT_MODEL or args.revision != DEFAULT_REVISION:
        return "--pipeline-check hanya untuk model dan revisi bawaan skrip (Qwen3-8B-Base ter-pin)."
    if len(args.train) != 1 or not args.expect_train_sha256:
        return "--pipeline-check butuh tepat satu berkas --train dan --expect-train-sha256."
    return None


def finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def describe_adapter_files(out_dir):
    """Berkas adapter di out_dir: nama, ukuran, sha256. Kosong bila tidak ada."""
    found = []
    for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
        f = Path(out_dir) / name
        if f.is_file():
            found.append({"name": name, "bytes": f.stat().st_size, "sha256": sha256_file(f)})
    return found


def summarize_pipeline_check(log_history, global_step, steps, seconds, peak_gib, adapter_files):
    """Ringkasan uji alur + daftar alasan gagal. ok hanya bila semua syarat terpenuhi. Tidak mengubah dtype."""
    losses = [h["loss"] for h in log_history if isinstance(h, dict) and "loss" in h]
    grads = [h.get("grad_norm") for h in log_history if isinstance(h, dict) and "loss" in h]
    problems = []
    if global_step != steps:
        problems.append(f"global_step {global_step} != langkah yang diminta {steps}")
    if len(losses) != steps:
        problems.append(f"jumlah loss tercatat {len(losses)} != {steps}")
    if not losses or not all(finite_number(v) for v in losses):
        problems.append("loss tidak finite atau tidak ada")
    if any(g is not None and not finite_number(g) for g in grads):
        problems.append("grad_norm tidak finite")
    if not any(f["name"].startswith("adapter_model") and f["bytes"] > 0 for f in adapter_files):
        problems.append("berkas bobot adapter tidak ada atau kosong")
    return {"steps_requested": steps, "global_step": global_step, "losses": losses, "grad_norms": grads,
            "seconds": round(seconds, 1), "cuda_max_memory_allocated_gib": peak_gib,
            "adapter_files": adapter_files, "problems": problems, "ok": not problems}


def b2_refusal(args):
    """Alasan penolakan --b2-run (str) atau None bila semua syarat terpenuhi. Hanya memeriksa argumen."""
    if not args.confirm_b2_d34:
        return "--b2-run butuh --confirm-b2-d34 (DECISIONS D34)."
    if args.dry_run or args.smoke or args.pipeline_check or args.confirm_phase1_gate_cleared:
        return ("--b2-run tidak boleh digabung dengan --dry-run, --smoke, --pipeline-check atau "
                "--confirm-phase1-gate-cleared (gerbang Fase 1 belum terpenuhi).")
    if args.model != DEFAULT_MODEL or args.revision != DEFAULT_REVISION:
        return "--b2-run hanya untuk model dan revisi bawaan skrip (Qwen3-8B-Base ter-pin)."
    if len(args.train) != 1:
        return "--b2-run butuh tepat satu berkas --train."
    if args.expect_train_sha256 and args.expect_train_sha256 != B2_TRAIN_SHA256:
        return "--expect-train-sha256 berbeda dari sha256 berkas yang diizinkan D34."
    if args.epochs != B2_EPOCHS:
        return f"--b2-run butuh --epochs {B2_EPOCHS}."
    ap = build_parser()
    changed = [n for n in B2_DEFAULT_ARGS if getattr(args, n) != ap.get_default(n)]
    if changed:
        return "--b2-run memakai argumen latih bawaan; yang berbeda: " + ", ".join(sorted(changed)) + "."
    return None


def summarize_b2_run(log_history, global_step, planned_steps, epoch, seconds, peak_gib, adapter_files,
                     val_before, val_after, post_error=None):
    """Ringkasan run B2 + daftar alasan gagal (kriteria S1 sampai S3 D34). ok hanya bila semua syarat terpenuhi.
    Tidak mengubah dtype atau pengaturan apa pun supaya run lolos."""
    losses = [h["loss"] for h in log_history if isinstance(h, dict) and "loss" in h]
    grads = [h.get("grad_norm") for h in log_history if isinstance(h, dict) and "loss" in h]
    problems = []
    if not isinstance(planned_steps, int) or isinstance(planned_steps, bool) or planned_steps < 1:
        problems.append(f"langkah yang direncanakan trainer tidak tercatat: {planned_steps!r}")
    elif global_step != planned_steps:
        problems.append(f"global_step {global_step} != langkah yang direncanakan trainer {planned_steps}")
    if not finite_number(epoch) or epoch < B2_EPOCHS - B2_EPOCH_TOLERANCE:
        problems.append(f"epoch belum lengkap: {epoch!r}")
    if len(losses) != global_step:
        problems.append(f"jumlah loss tercatat {len(losses)} != global_step {global_step}")
    if not losses or not all(finite_number(v) for v in losses):
        problems.append("loss tidak finite atau tidak ada")
    if any(not finite_number(g) for g in grads):
        problems.append("grad_norm tidak finite atau tidak tercatat")
    if not any(f["name"].startswith("adapter_model") and f["bytes"] > 0 for f in adapter_files):
        problems.append("berkas bobot adapter tidak ada atau kosong")
    if not finite_number(val_before):
        problems.append("validation loss sebelum training tidak finite atau tidak ada")
    if post_error:
        problems.append(f"evaluasi sesudah training gagal: {post_error}")
    elif not finite_number(val_after):
        problems.append("validation loss sesudah training tidak finite atau tidak ada")
    both = finite_number(val_before) and finite_number(val_after)
    return {"steps_planned_by_trainer": planned_steps, "global_step": global_step, "epoch": epoch,
            "losses": losses, "grad_norms": grads,
            "validation_loss_before": val_before, "validation_loss_after": val_after,
            "validation_loss_change": (val_after - val_before) if both else None,
            "seconds": round(seconds, 1), "cuda_max_memory_allocated_gib": peak_gib,
            "adapter_files": adapter_files, "problems": problems, "ok": not problems}


def eval_loss_of(metrics):
    """eval_loss dari hasil trainer.evaluate(); None bila tidak ada."""
    return metrics.get("eval_loss") if isinstance(metrics, dict) else None


def run_training(args, tokenizer, ids, train_rows, val_rows, manifest):
    import torch
    import transformers
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer

    b2 = getattr(args, "b2_run", False)
    if b2 and (args.pipeline_check or args.smoke):
        raise SystemExit("--b2-run tidak boleh digabung dengan --smoke atau --pipeline-check.")
    if b2 and not val_rows:
        raise SystemExit("--b2-run butuh baris validasi (validation loss sebelum dan sesudah training).")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA tidak tersedia (Kaggle: Accelerator GPU T4).")
    if torch.cuda.device_count() != 1:
        raise SystemExit(f"{torch.cuda.device_count()} GPU terlihat; skrip ini memakai tepat satu. "
                         "Jalankan dengan CUDA_VISIBLE_DEVICES=0 (SFTTrainer menolak nn.DataParallel).")
    if not hasattr(transformers, "Qwen3ForCausalLM"):
        raise SystemExit("transformers terpasang tidak punya Qwen3ForCausalLM; perbarui.")
    set_seed(args.seed)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    dtype_kw = ({"dtype": torch.float16} if int(transformers.__version__.split(".")[0]) >= 5
                else {"torch_dtype": torch.float16})
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, quantization_config=bnb, device_map={"": 0},
        attn_implementation="sdpa", trust_remote_code=False, **dtype_kw)
    model.config.use_cache = False
    model.enable_input_require_grads()

    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      bias="none", task_type="CAUSAL_LM", target_modules=list(LORA_TARGETS))
    model = get_peft_model(model, lora)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable:
        raise SystemExit("tidak ada parameter terlatih; target_modules tidak cocok.")
    bad = [n for n, p in trainable if p.dtype != torch.float32]
    if bad:
        raise SystemExit(f"parameter LoRA bukan fp32 ({len(bad)}, mis. {bad[0]}); fp16 AMP akan gagal.")
    n_train = sum(p.numel() for _, p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    manifest["trainable_params"] = n_train
    manifest["total_params_counted"] = n_all
    print(f"parameter terlatih: {n_train:,} dari {n_all:,} (hitungan; inti 4-bit dihitung terkemas)")

    steps_per_epoch = math.ceil(len(train_rows) / (args.batch_size * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, round(args.warmup_frac * total_steps))
    manifest.update(steps_per_epoch=steps_per_epoch, total_steps=total_steps, warmup_steps=warmup_steps)

    required = {"output_dir": str(args.output_dir)}
    if args.pipeline_check:
        total_steps = args.pipeline_steps
        manifest.update(total_steps=total_steps, warmup_steps=1)
        required["max_steps"] = total_steps
    optional = {
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "num_train_epochs": args.epochs,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "fp16": True,
        "bf16": False,
        "optim": "paged_adamw_8bit",
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": 5,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "report_to": "none",
        "seed": args.seed,
        "data_seed": args.seed,
        "remove_unused_columns": False,
        "packing": False,
        "max_length": args.max_len,
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "eos_token": IM_END,
        "eval_strategy": "epoch" if val_rows else "no",
    }
    if args.pipeline_check:
        optional.update(warmup_steps=1, logging_steps=1, save_strategy="no", eval_strategy="no")
    if b2:  # evaluasi dan checkpoint dimatikan selama training; evaluasi dipanggil eksplisit di bawah
        optional.update(logging_steps=1, save_strategy="no", eval_strategy="no")
    names = {f.name for f in dataclasses.fields(SFTConfig)}
    kw, dropped = select_config_kwargs(names, required, optional)
    for must in ("fp16", "gradient_checkpointing", "max_length", "per_device_train_batch_size",
                 "learning_rate", "num_train_epochs", "optim") + (
            ("save_strategy", "eval_strategy", "logging_steps") if b2 else ()):
        if must not in kw:
            raise SystemExit(f"SFTConfig versi ini tidak punya '{must}'; periksa versi trl.")
    if dropped:
        print(f"PERINGATAN: field SFTConfig tidak ada di versi ini dan dibuang: {dropped}")
    manifest["sft_config_dropped_fields"] = dropped
    cfg = SFTConfig(**kw)

    train_ds = Dataset.from_list(train_rows)
    eval_ds = Dataset.from_list(val_rows) if val_rows else None
    tok_kw = ("processing_class" if "processing_class" in
              __import__("inspect").signature(SFTTrainer.__init__).parameters else "tokenizer")
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, eval_dataset=eval_ds,
                         data_collator=ResponseOnlyCollator(ids["pad"]), **{tok_kw: tokenizer})

    cols = set(trainer.train_dataset.column_names)
    if not {"input_ids", "labels"} <= cols:
        raise SystemExit(f"dataset di trainer kehilangan kolom input_ids/labels: {sorted(cols)}")
    batch = next(iter(trainer.get_train_dataloader()))
    check_batch_masking(batch["input_ids"].tolist(), batch["labels"].tolist(),
                        batch["attention_mask"].tolist(), ids)
    print("pemeriksaan masking pada batch nyata: LULUS")
    manifest["batch_masking_check"] = "passed"
    manifest["cuda_max_memory_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)

    if args.smoke:
        manifest["smoke"] = {"trainer_constructed": True, "train_called": False, "optimizer_steps": 0}
        print("SMOKE selesai: model dimuat, LoRA terpasang, trainer dibangun, batch diperiksa. "
              "trainer.train() TIDAK dipanggil.")
        return manifest

    val_before = None
    if b2:  # gagal cepat: jalur evaluasi belum pernah jalan di pustaka asli
        before = trainer.evaluate()
        val_before = eval_loss_of(before)
        manifest["b2_validation_before"] = before
        if not finite_number(val_before):
            raise RuntimeError(f"validation loss sebelum training tidak finite atau tidak ada: {val_before!r}")
        print(f"validation loss sebelum training: {val_before}")

    t0 = time.time()
    result = trainer.train()
    seconds = time.time() - t0
    manifest["train_metrics"] = {k: v for k, v in result.metrics.items()}
    manifest["log_history_tail"] = trainer.state.log_history[-5:]
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    if b2:
        peak_gib = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        val_after, post_error = None, None
        try:  # adapter sudah tersimpan; kegagalan evaluasi tidak boleh menghilangkannya
            after = trainer.evaluate()
            val_after = eval_loss_of(after)
            manifest["b2_validation_after"] = after
        except Exception as e:  # noqa: BLE001 - dicatat apa adanya
            post_error = f"{type(e).__name__}: {e}"
        summary = summarize_b2_run(
            trainer.state.log_history, getattr(trainer.state, "global_step", None),
            getattr(trainer.state, "max_steps", None), getattr(trainer.state, "epoch", None), seconds, peak_gib,
            describe_adapter_files(args.output_dir), val_before, val_after, post_error)
        manifest["b2_run"] = summary
        manifest["cuda_max_memory_allocated_gib_after_eval"] = round(
            torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        print(json.dumps(summary, indent=2))
        if not summary["ok"]:
            raise RuntimeError("run B2 GAGAL: " + "; ".join(summary["problems"]))
        return manifest
    if args.pipeline_check:
        summary = summarize_pipeline_check(
            trainer.state.log_history, getattr(trainer.state, "global_step", None), args.pipeline_steps,
            seconds, round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
            describe_adapter_files(args.output_dir))
        manifest["pipeline_check"] = summary
        print(json.dumps(summary, indent=2))
        if not summary["ok"]:
            raise RuntimeError("uji alur GAGAL: " + "; ".join(summary["problems"]))
    return manifest


# ---------------------------------------------------------------- CLI
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", nargs="+", required=True, help="JSONL pasangan Track A (prompt/response)")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--system", default=None, help="pesan sistem opsional (default: tanpa)")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--drop-too-long", action="store_true")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--dry-run", action="store_true",
                    help="hanya tokenizer + data + masking; tanpa model, tanpa GPU")
    ap.add_argument("--smoke", action="store_true",
                    help="muat model + LoRA + trainer + periksa satu batch, lalu berhenti; tanpa training")
    ap.add_argument("--confirm-smoke-only-no-training", action="store_true",
                    help="pernyataan pemilik bahwa ini hanya uji pemuatan (DECISIONS D11), bukan training")
    ap.add_argument("--pipeline-check", action="store_true",
                    help="uji alur (DECISIONS D33): beberapa langkah optimizer + simpan adapter; bukan training")
    ap.add_argument("--confirm-pipeline-check-d33", action="store_true",
                    help="pernyataan pemilik bahwa ini hanya uji alur sesuai DECISIONS D33")
    ap.add_argument("--pipeline-steps", type=int, default=PIPELINE_DEFAULT_STEPS,
                    help=f"langkah optimizer untuk --pipeline-check (1 sampai {PIPELINE_MAX_STEPS})")
    ap.add_argument("--expect-train-sha256", default="",
                    help="tolak bila sha256 berkas --train berbeda (wajib untuk --pipeline-check)")
    ap.add_argument("--b2-run", action="store_true",
                    help="run terbatas (DECISIONS D34): evaluasi, satu epoch, simpan adapter, evaluasi lagi")
    ap.add_argument("--confirm-b2-d34", action="store_true",
                    help="pernyataan pemilik bahwa ini hanya run terbatas sesuai DECISIONS D34")
    ap.add_argument("--confirm-phase1-gate-cleared", action="store_true",
                    help="pernyataan pemilik bahwa gerbang Fase 1 ROADMAP terpenuhi; wajib untuk melatih")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.b2_run:
        reason = b2_refusal(args)
        if reason:
            print(f"DITOLAK: {reason}", file=sys.stderr)
            return EXIT_REFUSED
    elif args.pipeline_check:
        reason = pipeline_refusal(args)
        if reason:
            print(f"DITOLAK: {reason}", file=sys.stderr)
            return EXIT_REFUSED
    elif args.smoke and args.dry_run:
        print("DITOLAK: --smoke dan --dry-run tidak boleh dipakai bersamaan.", file=sys.stderr)
        return EXIT_REFUSED
    elif args.smoke:
        if not args.confirm_smoke_only_no_training:
            print("DITOLAK: --smoke butuh --confirm-smoke-only-no-training (DECISIONS D11).",
                  file=sys.stderr)
            return EXIT_REFUSED
    elif not args.dry_run and not args.confirm_phase1_gate_cleared:
        print("DITOLAK: ROADMAP 'Training rule' melarang training Track B sebelum gerbang Fase 1. "
              "Jalankan --dry-run, atau beri --confirm-phase1-gate-cleared hanya bila pemilik "
              "menyatakan gerbang terpenuhi.", file=sys.stderr)
        return EXIT_REFUSED
    if args.b2_run:
        try:
            b2_actual = sha256_file(args.train[0])
        except OSError as e:
            print(f"DATA/TOKENIZER GAGAL: {type(e).__name__}: {e}", file=sys.stderr)
            return EXIT_DATA
        if b2_actual != B2_TRAIN_SHA256:
            print("DITOLAK: sha256 berkas --train tidak sama dengan B2_TRAIN_SHA256 (DECISIONS D34).",
                  file=sys.stderr)
            return EXIT_REFUSED
    if args.expect_train_sha256:
        try:
            actual = [sha256_file(p) for p in args.train]
        except OSError as e:
            print(f"DATA/TOKENIZER GAGAL: {type(e).__name__}: {e}", file=sys.stderr)
            return EXIT_DATA
        if actual != [args.expect_train_sha256] * len(actual) or len(actual) != 1:
            print("DITOLAK: sha256 berkas --train tidak sama dengan --expect-train-sha256 "
                  "(atau lebih dari satu berkas diberikan).", file=sys.stderr)
            return EXIT_REFUSED
    if not args.dry_run:
        limit_to_one_gpu()
    try:
        pairs = load_pairs(args.train)
        train_pairs, val_pairs = split_by_instruction(pairs, args.val_frac, args.seed)
        if not train_pairs:
            raise ValueError("himpunan latih kosong setelah split")
        tok = load_tokenizer(args.model, args.revision)
        ids = check_special_tokens(tok)
        train_rows, dropped_tr = build_rows(tok, train_pairs, ids, args.max_len, args.system,
                                            args.drop_too_long)
        val_rows, dropped_va = ((build_rows(tok, val_pairs, ids, args.max_len, args.system,
                                            args.drop_too_long)) if val_pairs else ([], 0))
        check_rows_masking(train_rows + val_rows, ids)
        if args.pipeline_check:
            needed = args.pipeline_steps * args.batch_size * args.grad_accum
            if len(train_rows) < needed:
                raise ValueError(f"--pipeline-check butuh minimal {needed} baris latih, hanya {len(train_rows)}")
        if args.b2_run and not val_rows:
            raise ValueError("--b2-run butuh baris validasi (validation loss sebelum dan sesudah training)")
        mismatch = boundary_mismatches(tok, train_pairs + val_pairs, args.system)
    except (ValueError, OSError) as e:
        print(f"DATA/TOKENIZER GAGAL: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_DATA

    kinds = {}
    for pr in pairs:
        kinds[pr["kind"]] = kinds.get(pr["kind"], 0) + 1
    manifest = {
        "script": "train_qlora_sft.py", "script_version": __version__, "git_head": _git_head(),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "model": args.model, "revision": args.revision,
        "data_files": {p: sha256_file(p) for p in args.train},
        "pairs_total": len(pairs), "pairs_by_kind": kinds,
        "unique_instructions": len({p["instruction"] for p in pairs}),
        "train_rows": len(train_rows), "val_rows": len(val_rows),
        "dropped_too_long": dropped_tr + dropped_va,
        "boundary_token_mismatches": mismatch,
        "special_token_ids": ids,
        "response_tokens_supervised": sum(sum(1 for v in r["labels"] if v != IGNORE) for r in train_rows),
        "tokens_total": sum(len(r["input_ids"]) for r in train_rows),
        "dry_run": bool(args.dry_run),
        "mode": ("b2_run" if args.b2_run else "pipeline_check" if args.pipeline_check
                 else "dry_run" if args.dry_run else "smoke" if args.smoke else "train"),
    }
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    if args.dry_run:
        return 0

    manifest["library_versions"] = library_versions()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        run_training(args, tok, ids, train_rows, val_rows, manifest)
    except BaseException as e:
        manifest["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        (args.output_dir / ("b2_run_manifest.json" if args.b2_run
                            else "pipeline_check_manifest.json" if args.pipeline_check
                            else "smoke_manifest.json" if args.smoke else "train_manifest.json")).write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
