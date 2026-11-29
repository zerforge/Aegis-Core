"""Pembangkitan teks greedy dari model basis Hugging Face untuk penilaian buta (v0.1.0, prototipe).

Satu berkas prompt JSONL ({"id","prompt",...}); keluaran: JSON berisi lanjutan tiap prompt, metadata
(revisi model, versi pustaka, pengaturan decoding) dan heuristik otomatis per teks. Decoding greedy
(do_sample=False), jumlah token baru tetap, tanpa trust_remote_code. Heuristik (bukan penilaian
mutu): cjk_ratio (huruf CJK / semua huruf), distinct_3gram_ratio (1.0 = tanpa perulangan trigram),
id_stopword_share (kata fungsi Indonesia / (Indonesia + Inggris); perkiraan kasar bahasa).
Keluaran berisi teks buatan model: tinjau sebelum dibagikan.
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

__version__ = "0.1.0"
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


def run(a):
    import torch
    import transformers
    from eval_hf_bpb import dtype_kwarg, revision_record
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = load_prompts(a.prompts)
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
    eos = as_id_set(model.generation_config.eos_token_id) | as_id_set(tok.eos_token_id)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    t0, outs = time.time(), []
    for r in prompts:
        enc = tok(r["prompt"], return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=pad)
        new = gen[0, enc["input_ids"].shape[1]:].tolist()
        text = tok.decode(new, skip_special_tokens=True)
        outs.append({"id": r["id"], "prompt": r["prompt"], "text": text, "new_tokens": len(new),
                     "hit_eos": any(t in eos for t in new), "metrics": text_metrics(text)})
    return {"script_version": __version__, "model_id": a.model_id, "revision_arg": a.revision,
            **revision_record(a.model_id, a.revision),
            "dtype": "4bit" if a.load_4bit else a.dtype,
            "decoding": {"do_sample": False, "max_new_tokens": a.max_new_tokens},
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
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not 1 <= a.max_new_tokens <= 512:
        raise SystemExit("GALAT: --max-new-tokens harus 1..512")
    if Path(a.out).exists():
        raise SystemExit(f"GALAT: sudah ada: {a.out}")
    out = run(a)
    with open(a.out, "x", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"{len(out['outputs'])} teks; {out['seconds']} s; commit_hash_source={out['commit_hash_source']}")


if __name__ == "__main__":
    main()
