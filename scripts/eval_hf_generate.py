"""Pembangkitan teks greedy dari model basis Hugging Face untuk penilaian buta (v0.2.0, prototipe).

Satu berkas prompt JSONL ({"id","prompt",...}); keluaran: JSON berisi lanjutan tiap prompt, metadata
(revisi model, versi pustaka, pengaturan decoding) dan heuristik otomatis per teks. Decoding greedy
(do_sample=False), jumlah token baru tetap, tanpa trust_remote_code. Heuristik (bukan penilaian
mutu): cjk_ratio (huruf CJK / semua huruf), distinct_3gram_ratio (1.0 = tanpa perulangan trigram),
id_stopword_share (kata fungsi Indonesia / (Indonesia + Inggris); perkiraan kasar bahasa).
Keluaran berisi teks buatan model: tinjau sebelum dibagikan.

v0.2.0: generasi diberi `eos_token_id` (gabungan EOS generation_config dan tokenizer), sebab pada
Olmo-3-1025-7B generation_config tidak memuat EOS dan v0.1.0 terus menulis setelah <|endoftext|>
(P5, 2026-12-15). Tiap keluaran mencatat `eos_index` (indeks token EOS pertama atau None) dan
`tokens_after_eos` (harus 0); `text` tidak memuat EOS maupun token sesudahnya. Header mencatat `eos`.

Opsional `--adapter DIR`: pasang adapter LoRA (PEFT) lokal di atas model basis, hanya inferensi
(is_trainable=False, tanpa merge). DIR harus berisi adapter_config.json dan adapter_model.safetensors;
adapter_model.bin (pickle) ditolak. Header mencatat `adapter` (sha256 kedua berkas, base_model_name_or_path,
versi peft) hanya bila opsi dipakai; tanpa opsi, perilaku dan format header tidak berubah. `peft` hanya
diimpor bila opsi dipakai. Memuat adapter pada model sungguhan BELUM diverifikasi (tes hanya memakai objek palsu).
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

__version__ = "0.2.0"
ID_STOP = frozenset("yang dan di untuk dengan adalah dari pada dalam ini itu akan atau juga tidak dapat "
                    "oleh karena sebagai agar bagi serta sebuah para".split())
EN_STOP = frozenset("the and of to is in for with that are as on by this from or be it an can which".split())
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
WORD = re.compile(r"[A-Za-z']+")


def load_prompts(path):
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    if not rows:
        raise ValueError("berkas prompt kosong")
    ids = [r.get("id") for r in rows]
    if any(not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("id prompt harus ada dan unik")
    if any(not str(r.get("prompt", "")).strip() for r in rows):
        raise ValueError("ada prompt kosong")
    return rows


def text_metrics(text):
    letters = [c for c in text if c.isalpha()]
    words = [w.lower() for w in WORD.findall(text)]
    idc, enc = sum(w in ID_STOP for w in words), sum(w in EN_STOP for w in words)
    toks = text.split()
    grams = [tuple(toks[i:i + 3]) for i in range(len(toks) - 2)]
    return {"chars": len(text),
            "cjk_ratio": round(len(CJK.findall(text)) / len(letters), 4) if letters else None,
            "id_stopword_share": round(idc / (idc + enc), 4) if idc + enc else None,
            "distinct_3gram_ratio": round(len(set(grams)) / len(grams), 4) if grams else None}


def as_id_set(x):
    """eos_token_id bisa None, int, atau daftar."""
    if x is None:
        return set()
    return set(x) if isinstance(x, (list, tuple, set)) else {int(x)}


def eos_ids(model, tok):
    """EOS yang dipakai: gabungan generation_config model dan tokenizer."""
    return as_id_set(model.generation_config.eos_token_id) | as_id_set(tok.eos_token_id)


def first_eos_index(new, eos):
    """Indeks token EOS pertama di `new`, atau None bila tidak ada."""
    for i, t in enumerate(new):
        if t in eos:
            return i
    return None


ADAPTER_REQUIRED = ("adapter_config.json", "adapter_model.safetensors")
ADAPTER_REJECTED = ("adapter_model.bin",)


def check_adapter_dir(path):
    """Validasi direktori adapter secara lokal (tanpa peft). Mengembalikan Path; melempar ValueError."""
    d = Path(path)
    if not d.is_dir():
        raise ValueError(f"adapter bukan direktori: {path}")
    for name in ADAPTER_REQUIRED:
        if not (d / name).is_file():
            raise ValueError(f"adapter tidak lengkap, tidak ada {name}: {path}")
    for name in ADAPTER_REJECTED:
        if (d / name).exists():
            raise ValueError(f"adapter memuat {name} (format pickle) yang ditolak; pakai safetensors saja: {path}")
    return d


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def adapter_record(path, model_id, allow_base_mismatch=False):
    """Catatan adapter untuk header. Menolak bila base_model_name_or_path ada dan berbeda dari model_id."""
    d = check_adapter_dir(path)
    cfg_path = d / "adapter_config.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ValueError(f"adapter_config.json bukan JSON valid: {e}") from None
    if not isinstance(cfg, dict):
        raise ValueError("adapter_config.json harus berupa objek JSON")
    base = cfg.get("base_model_name_or_path")
    matches = None if base is None else base == model_id
    if matches is False and not allow_base_mismatch:
        raise ValueError(f"base_model_name_or_path adapter ({base!r}) berbeda dari --model-id ({model_id!r}); "
                         "periksa adapter atau pakai --allow-adapter-base-mismatch")
    return {"dir_name": d.name, "config_sha256": sha256_file(cfg_path),
            "weights_sha256": sha256_file(d / "adapter_model.safetensors"),
            "base_model_name_or_path": base, "base_matches_model_id": matches}


def adapter_from_args(a):
    """Catatan adapter dari argumen (None bila --adapter tidak dipakai). Dipanggil sebelum model dimuat."""
    path = getattr(a, "adapter", None)
    if not path:
        return None
    return adapter_record(path, a.model_id, getattr(a, "allow_adapter_base_mismatch", False))


def apply_adapter(model, path):
    """Pasang adapter lokal untuk inferensi saja. Mengembalikan (model_terbungkus, versi_peft)."""
    import peft
    wrapped = peft.PeftModel.from_pretrained(model, str(Path(path).resolve()), is_trainable=False)
    wrapped.eval()
    return wrapped, getattr(peft, "__version__", None)


def make_row(rid, prompt, new, eos, decode):
    """Satu keluaran. `text` = dekode token sebelum EOS pertama (EOS dan token sesudahnya dibuang)."""
    k = first_eos_index(new, eos)
    kept = new if k is None else new[:k]
    text = decode(kept)
    return {"id": rid, "prompt": prompt, "text": text, "new_tokens": len(new),
            "hit_eos": k is not None, "eos_index": k,
            "tokens_after_eos": 0 if k is None else len(new) - k - 1,
            "metrics": text_metrics(text)}


def run(a):
    import torch
    import transformers
    from eval_hf_bpb import dtype_kwarg, revision_record
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = load_prompts(a.prompts)
    adapter = adapter_from_args(a)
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
    base = model  # EOS dan perangkat selalu dari model basis, bukan dari pembungkus adapter
    eos = eos_ids(base, tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stop_kw = {"eos_token_id": sorted(eos)} if eos else {}
    device = base.device
    if adapter:
        model, adapter["peft_version"] = apply_adapter(base, a.adapter)
    t0, outs = time.time(), []
    for r in prompts:
        enc = tok(r["prompt"], return_tensors="pt").to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=pad, **stop_kw)
        new = gen[0, enc["input_ids"].shape[1]:].tolist()
        outs.append(make_row(r["id"], r["prompt"], new, eos,
                             lambda ids: tok.decode(ids, skip_special_tokens=True)))
    return {"script_version": __version__, "model_id": a.model_id, "revision_arg": a.revision,
            **revision_record(a.model_id, a.revision),
            "dtype": "4bit" if a.load_4bit else a.dtype,
            **({"adapter": adapter} if adapter else {}),
            "decoding": {"do_sample": False, "max_new_tokens": a.max_new_tokens},
            "eos": {"ids_used": sorted(eos),
                    "generation_config_ids": sorted(as_id_set(base.generation_config.eos_token_id)),
                    "tokenizer_id": tok.eos_token_id, "tokenizer_token": tok.eos_token},
            "prompts_file": Path(a.prompts).name,
            "prompts_sha256": hashlib.sha256(Path(a.prompts).read_bytes()).hexdigest(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "seconds": round(time.time() - t0, 1), "outputs": outs}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=100)
    ap.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--adapter", default=None, help="direktori adapter LoRA (PEFT) lokal; hanya inferensi")
    ap.add_argument("--allow-adapter-base-mismatch", action="store_true",
                    help="dengan --adapter: izinkan base_model_name_or_path berbeda dari --model-id (dicatat)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not 1 <= a.max_new_tokens <= 512:
        raise SystemExit("GALAT: --max-new-tokens harus 1..512")
    if a.allow_adapter_base_mismatch and not a.adapter:
        raise SystemExit("GALAT: --allow-adapter-base-mismatch butuh --adapter")
    if Path(a.out).exists():
        raise SystemExit(f"GALAT: sudah ada: {a.out}")
    try:
        adapter_from_args(a)  # gagal cepat sebelum model dimuat
    except ValueError as e:
        raise SystemExit(f"GALAT: {e}") from None
    out = run(a)
    with open(a.out, "x", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"{len(out['outputs'])} teks; {out['seconds']} s; commit_hash_source={out['commit_hash_source']}")


if __name__ == "__main__":
    main()
