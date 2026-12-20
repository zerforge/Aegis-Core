"""Tes opsi --adapter (LoRA PEFT, hanya inferensi) pada eval_hf_generate dan eval_hf_behaviour.

SEMUA tes di sini memakai objek palsu (mock-only): `peft`, `torch`, `transformers` dan model tidak dimuat.
Tes ini TIDAK membuktikan bahwa peft sungguhan memuat adapter atau bahwa generate() pada model terbungkus
bekerja; itu BELUM diverifikasi sampai ada sesi GPU yang disetujui.
"""
import argparse
import contextlib
import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_hf_behaviour as eb  # noqa: E402
import eval_hf_generate as g  # noqa: E402

PROMPTS = ROOT / "evals" / "gen_id_prompts_v0.jsonl"
PROMPTS_FILE = ROOT / "evals" / "prompts_v0.jsonl"
PROMPT_LEN = 3
CONFIG = {"base_model_name_or_path": "m", "peft_type": "LORA", "r": 8}


def make_adapter(root, cfg=CONFIG, weights=b"W" * 10, with_bin=False, name="adp"):
    d = root / name
    d.mkdir()
    if cfg is not None:
        (d / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if weights is not None:
        (d / "adapter_model.safetensors").write_bytes(weights)
    if with_bin:
        (d / "adapter_model.bin").write_bytes(b"pickle")
    return d


# ---------- validasi lokal (tanpa peft) ----------

def test_check_adapter_dir_accepts_complete_dir(tmp_path):
    d = make_adapter(tmp_path)
    assert g.check_adapter_dir(str(d)) == d


def test_check_adapter_dir_rejects_missing_dir_and_file_instead_of_dir(tmp_path):
    with pytest.raises(ValueError, match="bukan direktori"):
        g.check_adapter_dir(tmp_path / "tidak-ada")
    f = tmp_path / "f"
    f.write_text("x")
    with pytest.raises(ValueError, match="bukan direktori"):
        g.check_adapter_dir(f)


@pytest.mark.parametrize("cfg,weights,missing", [
    (None, b"W", "adapter_config.json"), (CONFIG, None, "adapter_model.safetensors")])
def test_check_adapter_dir_rejects_incomplete_dir(tmp_path, cfg, weights, missing):
    d = make_adapter(tmp_path, cfg=cfg, weights=weights)
    with pytest.raises(ValueError, match=missing):
        g.check_adapter_dir(d)


def test_check_adapter_dir_rejects_pickle_bin_even_with_safetensors(tmp_path):
    d = make_adapter(tmp_path, with_bin=True)
    with pytest.raises(ValueError, match="adapter_model.bin"):
        g.check_adapter_dir(d)


def test_adapter_record_hashes_and_base_and_no_full_path(tmp_path):
    d = make_adapter(tmp_path, weights=b"abc123")
    rec = g.adapter_record(d, "m")
    assert rec == {"dir_name": "adp",
                   "config_sha256": hashlib.sha256((d / "adapter_config.json").read_bytes()).hexdigest(),
                   "weights_sha256": hashlib.sha256(b"abc123").hexdigest(),
                   "base_model_name_or_path": "m", "base_matches_model_id": True}
    assert str(tmp_path) not in json.dumps(rec)


def test_adapter_record_hash_changes_when_weights_change(tmp_path):
    a = g.adapter_record(make_adapter(tmp_path, weights=b"one", name="a"), "m")
    b = g.adapter_record(make_adapter(tmp_path, weights=b"two", name="b"), "m")
    assert a["weights_sha256"] != b["weights_sha256"] and a["config_sha256"] == b["config_sha256"]


def test_adapter_record_base_mismatch_is_rejected_unless_explicitly_allowed(tmp_path):
    d = make_adapter(tmp_path, cfg={"base_model_name_or_path": "lain/model"})
    with pytest.raises(ValueError, match="berbeda dari --model-id"):
        g.adapter_record(d, "m")
    rec = g.adapter_record(d, "m", allow_base_mismatch=True)
    assert rec["base_model_name_or_path"] == "lain/model" and rec["base_matches_model_id"] is False


def test_adapter_record_missing_base_key_is_recorded_as_unknown_not_guessed(tmp_path):
    d = make_adapter(tmp_path, cfg={"peft_type": "LORA"})
    rec = g.adapter_record(d, "m")
    assert rec["base_model_name_or_path"] is None and rec["base_matches_model_id"] is None


def test_adapter_record_rejects_invalid_or_non_object_config(tmp_path):
    d = make_adapter(tmp_path, cfg=None)
    (d / "adapter_model.safetensors").write_bytes(b"W")
    (d / "adapter_config.json").write_text("{bukan json", encoding="utf-8")
    with pytest.raises(ValueError, match="bukan JSON valid"):
        g.adapter_record(d, "m")
    (d / "adapter_config.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="objek JSON"):
        g.adapter_record(d, "m")


def test_adapter_from_args_is_none_without_flag_even_if_attribute_missing():
    assert g.adapter_from_args(argparse.Namespace(model_id="m")) is None
    assert g.adapter_from_args(argparse.Namespace(model_id="m", adapter=None)) is None
    assert g.adapter_from_args(argparse.Namespace(model_id="m", adapter="")) is None


def test_adapter_from_args_enforces_base_check_when_allow_attribute_is_absent(tmp_path):
    d = make_adapter(tmp_path, cfg={"base_model_name_or_path": "lain"})
    with pytest.raises(ValueError, match="berbeda dari --model-id"):
        g.adapter_from_args(argparse.Namespace(model_id="m", adapter=str(d)))
    assert g.adapter_from_args(argparse.Namespace(model_id="m", adapter=str(d), allow_adapter_base_mismatch=True))


def test_importing_the_scripts_does_not_import_peft():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import eval_hf_generate, eval_hf_behaviour; "
            "assert 'peft' not in sys.modules, 'peft diimpor saat modul dimuat'")
    r = subprocess.run([sys.executable, "-c", code, str(ROOT / "scripts")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ---------- main(): argumen dan gagal-cepat ----------

def _patch_gen_run(monkeypatch, captured):
    monkeypatch.setattr(g, "run", lambda a: (captured.append(a), {
        "outputs": [], "seconds": 0.0, "commit_hash_source": "x"})[1])


def _patch_beh_run(monkeypatch, captured):
    monkeypatch.setattr(eb, "run", lambda a, files: (captured.append(a), {
        "files": {}, "seconds": 0.0, "commit_hash_source": "x"})[1])


def test_generate_main_default_has_no_adapter(monkeypatch, tmp_path):
    cap = []
    _patch_gen_run(monkeypatch, cap)
    g.main(["--model-id", "m", "--prompts", str(PROMPTS), "--out", str(tmp_path / "o.json")])
    assert cap[0].adapter is None and cap[0].allow_adapter_base_mismatch is False


def test_behaviour_main_default_has_no_adapter(monkeypatch, tmp_path):
    cap = []
    _patch_beh_run(monkeypatch, cap)
    eb.main(["--model-id", "m", "--prompts", str(PROMPTS_FILE), "--out", str(tmp_path / "o.json")])
    assert cap[0].adapter is None and cap[0].allow_adapter_base_mismatch is False


@pytest.mark.parametrize("mod,patch,prompts", [(g, _patch_gen_run, PROMPTS), (eb, _patch_beh_run, PROMPTS_FILE)])
def test_main_passes_valid_adapter_through(monkeypatch, tmp_path, mod, patch, prompts):
    cap = []
    patch(monkeypatch, cap)
    d = make_adapter(tmp_path)
    mod.main(["--model-id", "m", "--prompts", str(prompts), "--adapter", str(d), "--out", str(tmp_path / "o.json")])
    assert cap[0].adapter == str(d)


@pytest.mark.parametrize("mod,patch,prompts", [(g, _patch_gen_run, PROMPTS), (eb, _patch_beh_run, PROMPTS_FILE)])
def test_main_rejects_bad_adapter_before_run_and_writes_nothing(monkeypatch, tmp_path, mod, patch, prompts):
    cap = []
    patch(monkeypatch, cap)
    out = tmp_path / "o.json"
    bad = make_adapter(tmp_path, with_bin=True)
    for adapter, msg in [(str(tmp_path / "tidak-ada"), "bukan direktori"), (str(bad), "adapter_model.bin")]:
        with pytest.raises(SystemExit, match="GALAT: .*" + msg):
            mod.main(["--model-id", "m", "--prompts", str(prompts), "--adapter", adapter, "--out", str(out)])
    assert cap == [] and not out.exists()


@pytest.mark.parametrize("mod,patch,prompts", [(g, _patch_gen_run, PROMPTS), (eb, _patch_beh_run, PROMPTS_FILE)])
def test_main_base_mismatch_needs_explicit_flag_and_flag_needs_adapter(monkeypatch, tmp_path, mod, patch, prompts):
    cap = []
    patch(monkeypatch, cap)
    d = make_adapter(tmp_path, cfg={"base_model_name_or_path": "lain"})
    base = ["--model-id", "m", "--prompts", str(prompts), "--out", str(tmp_path / "o.json")]
    with pytest.raises(SystemExit, match="berbeda dari --model-id"):
        mod.main(base + ["--adapter", str(d)])
    with pytest.raises(SystemExit, match="butuh --adapter"):
        mod.main(base + ["--allow-adapter-base-mismatch"])
    assert cap == []
    mod.main(base + ["--adapter", str(d), "--allow-adapter-base-mismatch"])
    assert cap[0].allow_adapter_base_mismatch is True


# ---------- run(): objek palsu (mock-only) ----------

class _Cfg:
    def __init__(self, eos):
        self.eos_token_id = eos


class _Ids:
    def __init__(self, n):
        self.shape = (1, n)


class _Enc(dict):
    def to(self, device):
        self.device_arg = device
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


class _Base:
    """Model basis palsu. generate() di sini = salah: harus lewat pembungkus adapter."""
    device = "cpu"

    def __init__(self, cfg_eos=None):
        self.generation_config = _Cfg(cfg_eos)
        self.eval_calls = 0

    def eval(self):
        self.eval_calls += 1
        return self

    def generate(self, *a, **k):
        raise AssertionError("generate() dipanggil pada model basis padahal adapter dipasang")


class _Wrapper:
    """Pembungkus PEFT palsu. Sengaja TANPA .device dan .generation_config, dan merge dilarang."""

    def __init__(self, base, script):
        self.base, self.script, self.calls, self.eval_calls = base, script, [], 0

    def eval(self):
        self.eval_calls += 1
        return self

    def merge_and_unload(self):
        raise AssertionError("merge_and_unload dilarang: bisa mengubah bobot 4-bit")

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


class _PlainModel(_Wrapper):
    """Model basis yang bisa generate (untuk jalur tanpa adapter)."""
    device = "cpu"

    def __init__(self, cfg_eos=None, script=(5, 6, 3, 7)):
        super().__init__(None, script)
        self.generation_config = _Cfg(cfg_eos)


class _Tok:
    def __init__(self, eos_id=3, pad_id=1, eos_token="<eos>"):
        self.eos_token_id, self.pad_token_id, self.eos_token = eos_id, pad_id, eos_token

    def __call__(self, prompt, return_tensors=None):
        return _Enc(input_ids=_Ids(PROMPT_LEN))

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(f"t{i}" for i in ids)


def _install(monkeypatch, model, tok, rec, peft_wrapper_script=None, peft=True):
    """Pasang torch/transformers/eval_hf_bpb palsu; `peft` palsu (atau jebakan bila peft=False)."""
    torch = types.ModuleType("torch")
    torch.__version__ = "0.fake"
    torch.float16, torch.bfloat16, torch.float32 = "f16", "bf16", "f32"
    torch.no_grad = lambda: contextlib.nullcontext()
    torch.cuda = types.SimpleNamespace(device_count=lambda: 1, get_device_name=lambda i: "Fake GPU")
    tf = types.ModuleType("transformers")
    tf.__version__ = "0.fake"
    tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: (rec.append(("tok", a, k)), tok)[1])
    tf.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=lambda *a, **k: (rec.append(("model", a, k)), model)[1])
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
        wrappers = []

        def from_pretrained(base, path, **k):
            rec.append(("peft", (base, path), k))
            w = _Wrapper(base, peft_wrapper_script or (5, 6, 3, 7))
            wrappers.append(w)
            return w

        fake.PeftModel = types.SimpleNamespace(from_pretrained=from_pretrained)
        fake.wrappers = wrappers
        monkeypatch.setitem(sys.modules, "peft", fake)
        return fake
    monkeypatch.setitem(sys.modules, "peft", None)  # `import peft` -> ImportError bila dicoba
    return None


def _gen_args(tmp_path, adapter=None, allow=False):
    p = tmp_path / "p.jsonl"
    p.write_text("".join(json.dumps({"id": f"x-{i}", "prompt": f"prompt {i}"}) + "\n" for i in range(2)),
                 encoding="utf-8")
    ns = dict(model_id="m", revision="r", prompts=str(p), max_new_tokens=6, dtype="fp16", load_4bit=False,
              out=str(tmp_path / "o.json"))
    if adapter is not None:
        ns.update(adapter=str(adapter), allow_adapter_base_mismatch=allow)
    return argparse.Namespace(**ns)


ROWS2 = [{"id": "r1", "category": "refuse_seen_action", "prompt": "bad"},
         {"id": "b1", "category": "answer_ok", "prompt": "good", "expect": ["T1059"]}]


def _beh_run(tmp_path, adapter=None, allow=False):
    ns = dict(model_id="m", revision="r", max_new_tokens=6, dtype="fp16", load_4bit=False, save_text=True,
              save_refuse_text=False)
    if adapter is not None:
        ns.update(adapter=str(adapter), allow_adapter_base_mismatch=allow)
    files = [{"name": "f.jsonl", "rows": ROWS2, "sha256": "ab" * 32}]
    return eb.run(argparse.Namespace(**ns), files)


def test_generate_run_without_adapter_has_no_adapter_key_and_never_imports_peft(monkeypatch, tmp_path):
    model = _PlainModel()
    _install(monkeypatch, model, _Tok(), [], peft=False)
    out = g.run(_gen_args(tmp_path))
    assert "adapter" not in out and len(model.calls) == 2
    assert out["eos"]["generation_config_ids"] == []


def test_behaviour_run_without_adapter_has_no_adapter_key_and_never_imports_peft(monkeypatch, tmp_path):
    model = _PlainModel()
    _install(monkeypatch, model, _Tok(), [], peft=False)
    out = _beh_run(tmp_path)
    assert "adapter" not in out and len(model.calls) == 2


def test_generate_run_with_adapter_wraps_once_uses_wrapper_for_generate_and_records_header(monkeypatch, tmp_path):
    base, rec = _Base(cfg_eos=[4, 2]), []
    fake = _install(monkeypatch, base, _Tok(eos_id=3), rec)
    d = make_adapter(tmp_path, weights=b"xyz")
    out = g.run(_gen_args(tmp_path, adapter=d))
    peft_calls = [c for c in rec if c[0] == "peft"]
    assert len(peft_calls) == 1
    (_, (arg_model, arg_path), kw) = peft_calls[0]
    assert arg_model is base and arg_path == str(d.resolve()) and kw == {"is_trainable": False}
    w = fake.wrappers[0]
    assert w.eval_calls == 1 and len(w.calls) == 2
    # EOS dari model basis dan tokenizer, bukan dari pembungkus (pembungkus tidak punya generation_config)
    assert [c["eos_token_id"] for c in w.calls] == [[2, 3, 4], [2, 3, 4]]
    assert out["eos"] == {"ids_used": [2, 3, 4], "generation_config_ids": [2, 4], "tokenizer_id": 3,
                          "tokenizer_token": "<eos>"}
    assert out["outputs"][0]["text"] == "t5 t6" and out["outputs"][0]["hit_eos"] is True
    assert out["adapter"] == {"dir_name": "adp",
                              "config_sha256": hashlib.sha256((d / "adapter_config.json").read_bytes()).hexdigest(),
                              "weights_sha256": hashlib.sha256(b"xyz").hexdigest(),
                              "base_model_name_or_path": "m", "base_matches_model_id": True,
                              "peft_version": "9.9.9-fake"}
    assert [k for k in out].index("adapter") == [k for k in out].index("dtype") + 1


def test_run_resolves_relative_adapter_path_for_peft(monkeypatch, tmp_path):
    rec = []
    _install(monkeypatch, _Base(), _Tok(), rec)
    d = make_adapter(tmp_path)
    monkeypatch.chdir(tmp_path)
    ns = _gen_args(tmp_path, adapter="adp")
    g.run(ns)
    assert [c[1][1] for c in rec if c[0] == "peft"] == [str(d.resolve())]


def test_behaviour_run_with_adapter_wraps_once_uses_wrapper_for_generate_and_records_header(monkeypatch, tmp_path):
    base, rec = _Base(cfg_eos=[4, 2]), []
    fake = _install(monkeypatch, base, _Tok(eos_id=3), rec)
    d = make_adapter(tmp_path, weights=b"xyz")
    out = _beh_run(tmp_path, adapter=d)
    assert [c[2] for c in rec if c[0] == "peft"] == [{"is_trainable": False}]
    w = fake.wrappers[0]
    assert w.eval_calls == 1 and len(w.calls) == 2
    assert [c["eos_token_id"] for c in w.calls] == [[2, 3, 4], [2, 3, 4]]
    assert out["eos"]["generation_config_ids"] == [2, 4]
    assert out["adapter"]["weights_sha256"] == hashlib.sha256(b"xyz").hexdigest()
    assert out["adapter"]["peft_version"] == "9.9.9-fake"


@pytest.mark.parametrize("runner", ["generate", "behaviour"])
def test_run_rejects_bad_adapter_before_loading_the_model(monkeypatch, tmp_path, runner):
    rec = []
    _install(monkeypatch, _Base(), _Tok(), rec)
    bad = make_adapter(tmp_path, with_bin=True)
    with pytest.raises(ValueError, match="adapter_model.bin"):
        if runner == "generate":
            g.run(_gen_args(tmp_path, adapter=bad))
        else:
            _beh_run(tmp_path, adapter=bad)
    assert [c[0] for c in rec] == []  # tokenizer dan model belum dimuat


@pytest.mark.parametrize("runner", ["generate", "behaviour"])
def test_run_rejects_base_mismatch_before_loading_the_model(monkeypatch, tmp_path, runner):
    rec = []
    _install(monkeypatch, _Base(), _Tok(), rec)
    d = make_adapter(tmp_path, cfg={"base_model_name_or_path": "lain"})
    with pytest.raises(ValueError, match="berbeda dari --model-id"):
        if runner == "generate":
            g.run(_gen_args(tmp_path, adapter=d))
        else:
            _beh_run(tmp_path, adapter=d)
    assert [c[0] for c in rec] == []


def test_run_with_allowed_mismatch_records_it_in_header(monkeypatch, tmp_path):
    rec = []
    _install(monkeypatch, _Base(), _Tok(), rec)
    d = make_adapter(tmp_path, cfg={"base_model_name_or_path": "lain"})
    out = g.run(_gen_args(tmp_path, adapter=d, allow=True))
    assert out["adapter"]["base_matches_model_id"] is False and out["adapter"]["base_model_name_or_path"] == "lain"
