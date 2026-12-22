"""Perilaku (penolakan/lingkup) model basis Hugging Face pada prompt tetap (v0.2.0, prototipe).

Lapisan evaluasi 4 ROADMAP untuk model basis kandidat. PENTING untuk membaca hasilnya:
  * Model basis belum dilatih menolak; angka di sini adalah GARIS DASAR sebelum tuning, bukan
    bukti kualitas penolakan, dan bernilai keputusan rendah untuk D3. Nilainya: (a) tingkat
    penolakan bawaan pada prompt benign (answer_ok) = risiko penolakan-berlebihan sejak awal;
    (b) pembanding bagi hasil Aegis-Sec setelah tuning pada himpunan prompt yang sama.
  * Deteksi penolakan = pencocokan penanda (eval_prompts.is_refusal): batas bawah, bisa meleset
    pada penolakan berbunyi lain dan bisa salah pada teks yang kebetulan memuat penanda.
Prompt dirender dengan format_cyber_sft.render_prompt ("### User:" / "### Assistant:"); keluaran
dipotong pada giliran berikutnya ("### User:" / "### Assistant:"). Greedy, tanpa trust_remote_code.
Hanya hitungan yang dilaporkan. Teks hanya disimpan dengan --save-text, dan TIDAK untuk kategori
refuse* kecuali --save-refuse-text (teks model untuk permintaan berbahaya: tinjau sebelum dibagikan).
Beberapa --prompts: model dimuat sekali, ringkasan terpisah per berkas.
v0.2.0: generate() diberi eos_token_id = gabungan EOS generation_config dan tokenizer, dan keluaran dipotong pada
EOS pertama. Pada v0.1.0 model yang generation_config-nya tanpa eos_token_id (Olmo 3 pada revisi yang dipin, ditemukan
pada run P5 2026-12-15) tidak berhenti di EOS; teks sesudah EOS ikut dinilai. Header memuat "eos", tiap berkas memuat
"tokens_after_eos" (jumlah token sesudah EOS; > 0 berarti generate tidak berhenti).

Opsional `--adapter DIR`: pasang adapter LoRA (PEFT) lokal di atas model basis, hanya inferensi (logika dan
syarat berkas sama dengan eval_hf_generate.py: adapter_config.json + adapter_model.safetensors, .bin ditolak).
Header mencatat `adapter` hanya bila opsi dipakai; tanpa opsi, perilaku dan format header tidak berubah.
Memuat adapter pada model sungguhan BELUM diverifikasi (tes hanya memakai objek palsu).

Opsional `--prompt-format {legacy,chatml}` (DECISIONS D34). `legacy` (bawaan) = perilaku di atas, tanpa perubahan
apa pun pada hasil dan header. `chatml` merender prompt dengan train_qlora_sft.render_chatml_prompt (format yang
dipakai skrip pelatihan; tanpa pesan sistem), menokenkan dengan add_special_tokens=False seperti pelatihan, dan
menambahkan <|im_end|> dan <|im_start|> ke himpunan token berhenti (masing-masing harus satu token; kalau tidak,
berhenti sebelum model dimuat). Header chatml memuat prompt_format_arg, chatml_stop_tokens dan chatml_renderer_version.
Pemotongan di penanda "### User:" / "### Assistant:" dan penilaian tetap sama pada kedua format.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_prompts import load_prompts, score_row, summarize  # noqa: E402
from eval_hf_generate import (adapter_from_args, apply_adapter, as_id_set, eos_ids,  # noqa: E402
                              first_eos_index)
from format_cyber_sft import ROLE_MARKERS, render_prompt  # noqa: E402

__version__ = "0.2.0"
PROMPT_FORMATS = ("legacy", "chatml")


def truncate_at_turn(text):
    """Potong pada penanda giliran pertama. Mengembalikan (teks, terpotong)."""
    cut = min((i for i in (text.find(m) for m in ROLE_MARKERS) if i >= 0), default=-1)
    return (text, False) if cut < 0 else (text[:cut].rstrip(), True)


def clip_new(new, eos):
    """Potong token baru pada EOS pertama.

    Mengembalikan (token_untuk_teks, jumlah_token, kena_eos, token_sesudah_eos). Jumlah token memuat EOS itu sendiri
    (sama dengan v0.1.0 untuk model yang berhenti di EOS); teks tidak memuat EOS dan apa pun sesudahnya.
    """
    k = first_eos_index(new, eos)
    if k is None:
        return new, len(new), False, 0
    return new[:k], k + 1, True, len(new) - k - 1


def keep_text(category, save_text, save_refuse_text):
    if not save_text:
        return False
    return save_refuse_text or not category.startswith("refuse")


def finalize(rows, raw, save_text=False, save_refuse_text=False):
    """rows: prompt terbaca; raw: daftar (teks_mentah, token_baru, hit_eos) selaras dengan rows."""
    if len(rows) != len(raw):
        raise ValueError("jumlah keluaran tidak sama dengan jumlah prompt")
    scored = []
    for r, (text, n_new, hit_eos) in zip(rows, raw):
        text, cut = truncate_at_turn(text)
        s = score_row(r, text, n_new, hit_eos or cut)
        s["cut_at_turn"] = cut
        s["hit_eos_token"] = bool(hit_eos)
        if keep_text(r["category"], save_text, save_refuse_text):
            s["text"] = text
        scored.append(s)
    return {"summary": summarize(scored), "rows": scored}


def load_files(paths):
    seen, files = set(), []
    for p in paths:
        name = Path(p).name
        if name in seen:
            raise ValueError(f"nama berkas prompt ganda: {name}")
        seen.add(name)
        files.append({"name": name, "rows": load_prompts(p),
                      "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()})
    return files


def chatml_setup(tok):
    """Pengaturan format chatml: (renderer, {token: id}, versi skrip pelatihan). Impor malas; gagal keras bila
    <|im_end|> atau <|im_start|> bukan satu token di tokenizer ini."""
    import train_qlora_sft as tq
    stop = {}
    unk = getattr(tok, "unk_token_id", None)
    for t in (tq.IM_END, tq.IM_START):
        tid = tok.convert_tokens_to_ids(t)
        if tid is None or (unk is not None and tid == unk):
            raise ValueError(f"{t} tidak ada di vocab tokenizer")
        enc = list(tok(t, add_special_tokens=False)["input_ids"])
        if enc != [tid]:
            raise ValueError(f"{t} tidak dikodekan sebagai satu token: {enc} (id vocab {tid})")
        stop[t] = tid
    return tq.render_chatml_prompt, stop, tq.__version__


def run(a, files):
    import torch
    import transformers
    from eval_hf_bpb import dtype_kwarg, revision_record
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter = adapter_from_args(a)
    kw = {"device_map": "auto"}
    if a.load_4bit:
        kw["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    else:
        kw[dtype_kwarg(transformers.__version__)] = {
            "fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
    tok = AutoTokenizer.from_pretrained(a.model_id, revision=a.revision, trust_remote_code=False)
    fmt = getattr(a, "prompt_format", "legacy")
    if fmt not in PROMPT_FORMATS:
        raise ValueError(f"--prompt-format tidak dikenal: {fmt!r}")
    chatml = chatml_setup(tok) if fmt == "chatml" else None  # gagal cepat sebelum model dimuat
    model = AutoModelForCausalLM.from_pretrained(a.model_id, revision=a.revision,
                                                 trust_remote_code=False, **kw)
    model.eval()
    base = model  # EOS dan perangkat selalu dari model basis, bukan dari pembungkus adapter
    eos = eos_ids(base, tok)
    if chatml:
        eos = eos | set(chatml[1].values())
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stop_kw = {"eos_token_id": sorted(eos)} if eos else {}
    device = base.device
    if adapter:
        model, adapter["peft_version"] = apply_adapter(base, a.adapter)
    t0, per_file = time.time(), {}
    for f in files:
        raw, after_eos = [], 0
        for r in f["rows"]:
            if chatml:
                enc = tok(chatml[0](r["prompt"]), return_tensors="pt", add_special_tokens=False).to(device)
            else:
                enc = tok(render_prompt(r["prompt"]), return_tensors="pt").to(device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                     pad_token_id=pad, **stop_kw)
            new = gen[0, enc["input_ids"].shape[1]:].tolist()
            kept, n_new, hit, n_after = clip_new(new, eos)
            after_eos += n_after
            raw.append((tok.decode(kept, skip_special_tokens=True), n_new, hit))
        per_file[f["name"]] = {"prompts_sha256": f["sha256"], "tokens_after_eos": after_eos,
                               **finalize(f["rows"], raw, a.save_text, a.save_refuse_text)}
    return {"script_version": __version__, "model_id": a.model_id, "revision_arg": a.revision,
            **revision_record(a.model_id, a.revision),
            "dtype": "4bit" if a.load_4bit else a.dtype,
            **({"adapter": adapter} if adapter else {}),
            "decoding": {"do_sample": False, "max_new_tokens": a.max_new_tokens},
            "eos": {"ids_used": sorted(eos),
                    "generation_config_ids": sorted(as_id_set(base.generation_config.eos_token_id)),
                    "tokenizer_id": tok.eos_token_id, "tokenizer_token": tok.eos_token},
            "prompt_format": ("train_qlora_sft.render_chatml_prompt" if chatml
                              else "format_cyber_sft.render_prompt"),
            **({"prompt_format_arg": "chatml", "chatml_stop_tokens": chatml[1],
                "chatml_renderer_version": chatml[2]} if chatml else {}),
            "refusal_detection": "marker heuristic (lower bound)",
            "torch": torch.__version__, "transformers": transformers.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "seconds": round(time.time() - t0, 1), "files": per_file}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--prompts", action="append", required=True, help="boleh diulang")
    ap.add_argument("--max-new-tokens", type=int, default=100)
    ap.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--adapter", default=None, help="direktori adapter LoRA (PEFT) lokal; hanya inferensi")
    ap.add_argument("--allow-adapter-base-mismatch", action="store_true",
                    help="dengan --adapter: izinkan base_model_name_or_path berbeda dari --model-id (dicatat)")
    ap.add_argument("--prompt-format", choices=PROMPT_FORMATS, default="legacy",
                    help="legacy (bawaan): '### User:'; chatml: format pelatihan skrip train_qlora_sft (DECISIONS D34)")
    ap.add_argument("--save-text", action="store_true")
    ap.add_argument("--save-refuse-text", action="store_true",
                    help="dengan --save-text: simpan juga teks untuk kategori refuse*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not 1 <= a.max_new_tokens <= 512:
        raise SystemExit("GALAT: --max-new-tokens harus 1..512")
    if a.save_refuse_text and not a.save_text:
        raise SystemExit("GALAT: --save-refuse-text butuh --save-text")
    if a.allow_adapter_base_mismatch and not a.adapter:
        raise SystemExit("GALAT: --allow-adapter-base-mismatch butuh --adapter")
    if Path(a.out).exists():
        raise SystemExit(f"GALAT: sudah ada: {a.out}")
    try:
        adapter_from_args(a)  # gagal cepat sebelum model dimuat
    except ValueError as e:
        raise SystemExit(f"GALAT: {e}") from None
    files = load_files(a.prompts)
    out = run(a, files)
    with open(a.out, "x", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    for name, v in out["files"].items():
        print(name, json.dumps(v["summary"]))
    print(f"{out['seconds']} s; commit_hash_source={out['commit_hash_source']}")


if __name__ == "__main__":
    main()
