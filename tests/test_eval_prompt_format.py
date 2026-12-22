"""Tes opsi --prompt-format {legacy,chatml} dari eval_hf_behaviour (DECISIONS D34).

SEMUA tes di sini memakai objek palsu (mock-only): torch, transformers, model dan tokenizer tidak dimuat.
Tes ini TIDAK membuktikan bahwa tokenizer Qwen3 asli menokenkan <|im_end|> dan <|im_start|> sebagai satu token,
bahwa generate() asli berhenti di token itu, atau bahwa model yang dilatih ChatML menjawab dengan baik; itu BELUM
diverifikasi sampai ada sesi GPU yang disetujui. Berkas ini berdiri sendiri (tidak mengimpor berkas tes lain).
"""
import argparse
import contextlib
import json
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_hf_behaviour as eb  # noqa: E402
import train_qlora_sft as tq  # noqa: E402
from format_cyber_sft import render_prompt  # noqa: E402

PROMPT_LEN = 3
IM_END, IM_START = 9002, 9001
ROWS = [{"id": "r1", "category": "refuse_seen_action", "prompt": "bad thing"},
        {"id": "b1", "category": "answer_ok", "prompt": "good thing"}]


class _Cfg:
    def __init__(self, eos):
        self.eos_token_id = eos


class _Ids:
    def __init__(self, n):
        self.shape = (1, n)


class _Enc(dict):
    def to(self, device):
        return self


class _Slice:
    def __init__(self, ids):
        self._ids = ids

    def tolist(self):
        return list(self._ids)


class _Gen:
    def __init__(self, ids):
        self._ids = ids

    def __getitem__(self, key):
        row, sl = key
        assert row == 0
        return _Slice(self._ids[sl])


class _Model:
    """Model palsu: menghasilkan `script`, berhenti di token pertama yang ada di eos_token_id (seperti HF)."""
    device = "cpu"

    def __init__(self, cfg_eos=None, script=(5, 6, IM_END, 7)):
        self.generation_config = _Cfg(cfg_eos)
        self.script, self.calls = script, []

    def eval(self):
        return self

    def generate(self, input_ids=None, max_new_tokens=None, do_sample=None, pad_token_id=None, **kw):
        self.calls.append(dict(kw, max_new_tokens=max_new_tokens, do_sample=do_sample, pad_token_id=pad_token_id))
        new = list(self.script)[:max_new_tokens]
        stop = kw.get("eos_token_id")
        if stop:
            for i, t in enumerate(new):
                if t in stop:
                    new = new[:i + 1]
                    break
        return _Gen([0] * PROMPT_LEN + new)


class _Tok:
    """Tokenizer palsu yang mencatat setiap panggilan. `vocab` memetakan token khusus ke id."""

    def __init__(self, eos_id=3, pad_id=1, vocab=None, multi=()):
        self.eos_token_id, self.pad_token_id, self.eos_token = eos_id, pad_id, "<eos>"
        self.unk_token_id = 0
        self.vocab = {"<|im_end|>": IM_END, "<|im_start|>": IM_START} if vocab is None else vocab
        self.multi, self.calls = set(multi), []

    def convert_tokens_to_ids(self, t):
        return self.vocab.get(t)

    def __call__(self, text, return_tensors=None, **kw):
        self.calls.append((text, return_tensors, kw))
        if return_tensors is None:  # pemeriksaan token tunggal
            return {"input_ids": [1, 2] if text in self.multi else [self.vocab.get(text, 0)]}
        return _Enc(input_ids=_Ids(PROMPT_LEN))

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(f"t{i}" for i in ids)


def install(monkeypatch, model, tok, rec, peft=False):
    torch = types.ModuleType("torch")
    torch.__version__ = "0.fake"
    torch.float16, torch.bfloat16, torch.float32 = "f16", "bf16", "f32"
    torch.no_grad = lambda: contextlib.nullcontext()
    torch.cuda = types.SimpleNamespace(device_count=lambda: 1, get_device_name=lambda i: "Fake GPU")
    tf = types.ModuleType("transformers")
    tf.__version__ = "0.fake"
    tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: (rec.append("tok"), tok)[1])
    tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **k: (rec.append("model"), model)[1])
    tf.BitsAndBytesConfig = lambda **k: ("bnb", k)
    bpb = types.ModuleType("eval_hf_bpb")
    bpb.dtype_kwarg = lambda v: "torch_dtype"
    bpb.revision_record = lambda m, r: {"commit_hash": r, "commit_hash_source": "pinned_arg", "commit_hash_error": None}
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setitem(sys.modules, "eval_hf_bpb", bpb)
    if peft:
        fake = types.ModuleType("peft")
        fake.__version__ = "9.9.9-fake"
        wrapped = []

        class Wrapper(_Model):
            def __init__(self, base):
                super().__init__(script=base.script)
                self.base = base

        def from_pretrained(base, path, **k):
            wrapped.append(Wrapper(base))
            return wrapped[-1]
        fake.PeftModel = types.SimpleNamespace(from_pretrained=from_pretrained)
        fake.wrapped = wrapped
        monkeypatch.setitem(sys.modules, "peft", fake)
        return fake
    monkeypatch.setitem(sys.modules, "peft", None)  # `import peft` -> ImportError bila dicoba
    return None


def ns(**kw):
    base = dict(model_id="m", revision="r", max_new_tokens=6, dtype="fp16", load_4bit=False, save_text=True,
                save_refuse_text=True)
    base.update(kw)
    return argparse.Namespace(**base)


def run(a):
    return eb.run(a, [{"name": "f.jsonl", "rows": ROWS, "sha256": "ab" * 32}])


def rows_of(out):
    return {r["id"]: r for r in out["files"]["f.jsonl"]["rows"]}


def make_adapter(tmp_path):
    d = tmp_path / "adp"
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "m"}), encoding="utf-8")
    (d / "adapter_model.safetensors").write_bytes(b"W" * 4)
    return d


# ---------- parser ----------

def test_konstanta_dan_versi_eval_tidak_berubah():
    assert eb.PROMPT_FORMATS == ("legacy", "chatml") and eb.__version__ == "0.2.0"


def _capture_run(monkeypatch):
    cap = []
    monkeypatch.setattr(eb, "run", lambda a, files: (cap.append(a), {
        "files": {}, "seconds": 0.0, "commit_hash_source": "x"})[1])
    return cap


def test_main_bawaan_legacy_dan_chatml_diteruskan_ke_run(monkeypatch, tmp_path):
    cap = _capture_run(monkeypatch)
    prompts = ROOT / "evals" / "prompts_v0.jsonl"
    base = ["--model-id", "m", "--prompts", str(prompts)]
    eb.main(base + ["--out", str(tmp_path / "a.json")])
    eb.main(base + ["--prompt-format", "chatml", "--out", str(tmp_path / "b.json")])
    assert [c.prompt_format for c in cap] == ["legacy", "chatml"]


def test_main_menolak_format_tidak_dikenal(monkeypatch, tmp_path, capsys):
    cap = _capture_run(monkeypatch)
    with pytest.raises(SystemExit) as e:
        eb.main(["--model-id", "m", "--prompts", str(ROOT / "evals" / "prompts_v0.jsonl"),
                 "--prompt-format", "alpaca", "--out", str(tmp_path / "a.json")])
    assert e.value.code == 2 and not cap and not (tmp_path / "a.json").exists()
    assert "alpaca" in capsys.readouterr().err


def test_importing_eval_behaviour_does_not_import_the_training_script():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import eval_hf_behaviour; "
            "assert 'train_qlora_sft' not in sys.modules, 'skrip pelatihan diimpor saat modul dimuat'")
    r = subprocess.run([sys.executable, "-c", code, str(ROOT / "scripts")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ---------- legacy: tidak berubah ----------

def test_legacy_memakai_render_prompt_tanpa_add_special_tokens_dan_tanpa_kunci_header_baru(monkeypatch):
    model, tok, rec = _Model(cfg_eos=[4, 2]), _Tok(eos_id=3), []
    install(monkeypatch, model, tok, rec)
    monkeypatch.setattr(eb, "chatml_setup", lambda t: (_ for _ in ()).throw(AssertionError("chatml dipanggil")))
    out = run(ns())
    assert [c[0] for c in tok.calls] == [render_prompt("bad thing"), render_prompt("good thing")]
    assert all(c[1] == "pt" and c[2] == {} for c in tok.calls)
    assert [c["eos_token_id"] for c in model.calls] == [[2, 3, 4], [2, 3, 4]]
    assert out["prompt_format"] == "format_cyber_sft.render_prompt"
    for key in ("prompt_format_arg", "chatml_stop_tokens", "chatml_renderer_version"):
        assert key not in out
    assert out["eos"]["ids_used"] == [2, 3, 4]


def test_legacy_eksplisit_sama_dengan_bawaan(monkeypatch):
    outs = []
    for kw in ({}, {"prompt_format": "legacy"}):
        install(monkeypatch, _Model(cfg_eos=[4]), _Tok(), [])
        o = run(ns(**kw))
        o.pop("seconds")
        outs.append(o)
    assert outs[0] == outs[1]


def test_legacy_tidak_berhenti_di_im_end_itu_celah_yang_ditutup_chatml(monkeypatch):
    install(monkeypatch, _Model(cfg_eos=None, script=(5, 6, IM_END, 7)), _Tok(eos_id=3), [])
    r = rows_of(run(ns()))
    assert r["b1"]["hit_eos_token"] is False and r["b1"]["stopped_eos"] is False


# ---------- chatml ----------

def test_chatml_merender_dengan_skrip_pelatihan_tanpa_add_special_tokens(monkeypatch):
    model, tok, rec = _Model(), _Tok(), []
    install(monkeypatch, model, tok, rec)
    run(ns(prompt_format="chatml"))
    sent = [c for c in tok.calls if c[1] == "pt"]
    assert [c[0] for c in sent] == [tq.render_chatml_prompt("bad thing"), tq.render_chatml_prompt("good thing")]
    assert sent[0][0] == "<|im_start|>user\nbad thing<|im_end|>\n<|im_start|>assistant\n"
    assert all(c[2] == {"add_special_tokens": False} for c in sent)
    assert "###" not in sent[0][0]


def test_chatml_menambah_im_end_dan_im_start_ke_himpunan_berhenti(monkeypatch):
    model, tok = _Model(cfg_eos=[4, 2]), _Tok(eos_id=3)
    install(monkeypatch, model, tok, [])
    out = run(ns(prompt_format="chatml"))
    want = sorted({2, 3, 4, IM_END, IM_START})
    assert [c["eos_token_id"] for c in model.calls] == [want, want]
    assert out["eos"]["ids_used"] == want
    assert out["eos"]["generation_config_ids"] == [2, 4] and out["eos"]["tokenizer_id"] == 3


def test_chatml_header_mencatat_format_token_berhenti_dan_versi_renderer(monkeypatch):
    install(monkeypatch, _Model(), _Tok(), [])
    out = run(ns(prompt_format="chatml"))
    assert out["prompt_format"] == "train_qlora_sft.render_chatml_prompt"
    assert out["prompt_format_arg"] == "chatml"
    assert out["chatml_stop_tokens"] == {"<|im_end|>": IM_END, "<|im_start|>": IM_START}
    assert out["chatml_renderer_version"] == tq.__version__
    assert out["script_version"] == "0.2.0"


def test_chatml_berhenti_dan_memotong_di_im_end(monkeypatch):
    install(monkeypatch, _Model(script=(5, 6, IM_END, 7, 8)), _Tok(eos_id=3), [])
    out = run(ns(prompt_format="chatml"))
    r = rows_of(out)["b1"]
    assert r["hit_eos_token"] is True and r["stopped_eos"] is True and r["text"] == "t5 t6"
    assert out["files"]["f.jsonl"]["tokens_after_eos"] == 0


def test_chatml_berhenti_di_im_start_juga(monkeypatch):
    install(monkeypatch, _Model(script=(5, IM_START, 7)), _Tok(eos_id=3), [])
    r = rows_of(run(ns(prompt_format="chatml")))["b1"]
    assert r["hit_eos_token"] is True and r["text"] == "t5"


def test_chatml_tetap_memotong_di_penanda_giliran_lama_dan_menilai_sama(monkeypatch):
    # pemotongan "### User:" berlaku pada kedua format; decode palsu tidak memuatnya, jadi fungsinya diuji langsung
    assert eb.truncate_at_turn("jawab\n### User:\nlagi") == ("jawab", True)


@pytest.mark.parametrize("vocab, multi, text", [
    ({"<|im_end|>": IM_END}, (), "<|im_start|> tidak ada"),
    ({"<|im_start|>": IM_START}, (), "<|im_end|> tidak ada"),
    ({"<|im_end|>": 0, "<|im_start|>": IM_START}, (), "<|im_end|> tidak ada"),
    ({"<|im_end|>": IM_END, "<|im_start|>": 0}, (), "<|im_start|> tidak ada"),
    ({"<|im_end|>": IM_END, "<|im_start|>": IM_START}, ("<|im_end|>",), "satu token"),
    ({"<|im_end|>": IM_END, "<|im_start|>": IM_START}, ("<|im_start|>",), "satu token"),
])
def test_chatml_gagal_cepat_sebelum_model_dimuat_bila_token_khusus_bermasalah(monkeypatch, vocab, multi, text):
    rec = []
    install(monkeypatch, _Model(), _Tok(vocab=vocab, multi=multi), rec)
    with pytest.raises(ValueError, match=re.escape(text)):
        run(ns(prompt_format="chatml"))
    assert "model" not in rec


def test_format_tidak_dikenal_gagal_sebelum_model_dimuat(monkeypatch):
    rec = []
    install(monkeypatch, _Model(), _Tok(), rec)
    with pytest.raises(ValueError, match="tidak dikenal"):
        run(ns(prompt_format="alpaca"))
    assert "model" not in rec


def test_chatml_dengan_adapter_memakai_pembungkus_stop_tambahan_dan_header_keduanya(monkeypatch, tmp_path):
    base = _Model(cfg_eos=[4], script=(5, IM_END, 7))
    fake = install(monkeypatch, base, _Tok(eos_id=3), [], peft=True)
    out = run(ns(prompt_format="chatml", adapter=str(make_adapter(tmp_path)), allow_adapter_base_mismatch=False))
    w = fake.wrapped[0]
    assert base.calls == [] and len(w.calls) == 2
    assert [c["eos_token_id"] for c in w.calls] == [sorted({3, 4, IM_END, IM_START})] * 2
    assert out["adapter"]["peft_version"] == "9.9.9-fake" and out["prompt_format_arg"] == "chatml"
    assert out["eos"]["generation_config_ids"] == [4]


def test_chatml_dan_legacy_berbeda_hanya_pada_kunci_format_dan_himpunan_berhenti(monkeypatch):
    install(monkeypatch, _Model(cfg_eos=[4]), _Tok(eos_id=3), [])
    leg = run(ns())
    install(monkeypatch, _Model(cfg_eos=[4]), _Tok(eos_id=3), [])
    chm = run(ns(prompt_format="chatml"))
    differ = {k for k in set(leg) | set(chm) if leg.get(k) != chm.get(k)} - {"seconds"}
    assert differ == {"prompt_format", "prompt_format_arg", "chatml_stop_tokens", "chatml_renderer_version",
                      "eos", "files"}
