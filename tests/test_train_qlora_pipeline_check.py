"""Tes mode --pipeline-check dari train_qlora_sft (DECISIONS D33). Logika CPU; torch, transformers, peft dan trl
diganti objek PALSU. Tes ini TIDAK memverifikasi perilaku pustaka asli, GPU, memori T4 atau stabilitas fp16:
itu hanya bisa dilihat dari satu sesi Kaggle nyata. Berkas ini berdiri sendiri (tidak mengimpor berkas tes lain)."""
import dataclasses
import hashlib
import json
import math
import re
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_qlora_sft as tq  # noqa: E402
from format_cyber_sft import render_prompt  # noqa: E402

SPECIALS = {tq.IM_START: 9001, tq.IM_END: 9002, tq.ENDOFTEXT: 9003}


class FakeTok:
    unk_token_id = 0
    pad_token_id = None

    def __call__(self, text, add_special_tokens=False):
        out = []
        for part in re.split("(" + "|".join(re.escape(s) for s in SPECIALS) + ")", text):
            if part:
                out.extend([SPECIALS[part]] if part in SPECIALS else [ord(c) for c in part])
        return {"input_ids": out}

    def convert_tokens_to_ids(self, tok):
        return SPECIALS.get(tok, 0)

    def save_pretrained(self, path):
        pass


def write_data(tmp_path, n=60, name="t.jsonl"):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps({"prompt": render_prompt(f"i{i}"), "response": "r"})
                           for i in range(n)) + "\n", encoding="utf-8")
    return p


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pc_args(tmp_path, data, extra=(), expect=True, confirm=True, steps=None):
    a = ["--train", str(data), "--output-dir", str(tmp_path / "o"), "--pipeline-check"]
    if confirm:
        a.append("--confirm-pipeline-check-d33")
    if expect:
        a += ["--expect-train-sha256", sha(data)]
    if steps is not None:
        a += ["--pipeline-steps", str(steps)]
    return a + list(extra)


def no_heavy(monkeypatch):
    seen = {"tok": 0}

    def tok(m, r):
        seen["tok"] += 1
        return FakeTok()
    monkeypatch.setattr(tq, "load_tokenizer", tok)

    def run(args, tk, ids, tr, va, manifest):
        seen["args"] = args
        manifest["marker"] = 1
    monkeypatch.setattr(tq, "run_training", run)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    return seen


# ------------------------------------------------------------------ penolakan di main()
def test_konstanta_batas():
    assert tq.PIPELINE_DEFAULT_STEPS == 3 and tq.PIPELINE_MAX_STEPS == 5
    assert tq.__version__ == "0.2.0"


def test_flag_mati_secara_bawaan():
    a = tq.build_parser().parse_args(["--train", "x", "--output-dir", "o"])
    assert a.pipeline_check is False and a.confirm_pipeline_check_d33 is False
    assert a.pipeline_steps == 3 and a.expect_train_sha256 == ""


def test_pipeline_check_ok_menulis_manifest_sendiri(tmp_path, monkeypatch):
    seen = no_heavy(monkeypatch)
    d = write_data(tmp_path)
    assert tq.main(pc_args(tmp_path, d)) == 0
    out = tmp_path / "o"
    assert seen["args"].pipeline_check is True
    man = json.loads((out / "pipeline_check_manifest.json").read_text(encoding="utf-8"))
    assert man["mode"] == "pipeline_check" and man["marker"] == 1
    assert not (out / "train_manifest.json").exists() and not (out / "smoke_manifest.json").exists()
    assert man["data_files"] == {str(d): sha(d)}


@pytest.mark.parametrize("kw", [
    {"confirm": False},
    {"expect": False},
    {"steps": 0}, {"steps": 6}, {"steps": -1},
])
def test_main_menolak_argumen_pipeline_yang_tidak_lengkap(tmp_path, monkeypatch, capsys, kw):
    seen = no_heavy(monkeypatch)
    d = write_data(tmp_path)
    assert tq.main(pc_args(tmp_path, d, **kw)) == tq.EXIT_REFUSED
    assert "DITOLAK" in capsys.readouterr().err
    assert seen["tok"] == 0 and "args" not in seen and not (tmp_path / "o").exists()


@pytest.mark.parametrize("extra", [
    ["--dry-run"], ["--smoke", "--confirm-smoke-only-no-training"], ["--confirm-phase1-gate-cleared"],
    ["--model", "Qwen/Qwen3-8B"], ["--revision", "deadbeef"],
])
def test_main_menolak_kombinasi_dan_model_lain(tmp_path, monkeypatch, extra):
    seen = no_heavy(monkeypatch)
    d = write_data(tmp_path)
    assert tq.main(pc_args(tmp_path, d, extra)) == tq.EXIT_REFUSED
    assert seen["tok"] == 0 and "args" not in seen


def test_main_menolak_dua_berkas_dan_hash_berbeda(tmp_path, monkeypatch, capsys):
    seen = no_heavy(monkeypatch)
    d, d2 = write_data(tmp_path), write_data(tmp_path, name="u.jsonl")
    a = pc_args(tmp_path, d)
    a[1:2] = [str(d), str(d2)]
    assert tq.main(a) == tq.EXIT_REFUSED
    bad = pc_args(tmp_path, d)
    bad[bad.index("--expect-train-sha256") + 1] = "0" * 64
    assert tq.main(bad) == tq.EXIT_REFUSED
    assert "sha256" in capsys.readouterr().err and seen["tok"] == 0 and "args" not in seen


def test_hash_berkas_hilang_exit_3(tmp_path, monkeypatch, capsys):
    seen = no_heavy(monkeypatch)
    a = pc_args(tmp_path, write_data(tmp_path))
    a[1] = str(tmp_path / "tidak_ada.jsonl")
    assert tq.main(a) == tq.EXIT_DATA and "Traceback" not in capsys.readouterr().err and seen["tok"] == 0


def test_baris_latih_kurang_dari_kebutuhan_exit_3(tmp_path, monkeypatch, capsys):
    seen = no_heavy(monkeypatch)
    d = write_data(tmp_path, n=40)  # 3 langkah x 1 x 16 = 48 baris dibutuhkan
    assert tq.main(pc_args(tmp_path, d)) == tq.EXIT_DATA
    assert "48" in capsys.readouterr().err and "args" not in seen


def test_batas_baris_tepat_lolos_dengan_satu_langkah(tmp_path, monkeypatch):
    no_heavy(monkeypatch)
    d = write_data(tmp_path, n=40)
    assert tq.main(pc_args(tmp_path, d, steps=1)) == 0  # 1 x 16 = 16 <= baris latih


def test_flag_konfirmasi_saja_tidak_membuka_training(tmp_path, monkeypatch):
    seen = no_heavy(monkeypatch)
    d = write_data(tmp_path)
    a = ["--train", str(d), "--output-dir", str(tmp_path / "o"), "--confirm-pipeline-check-d33"]
    assert tq.main(a) == tq.EXIT_REFUSED and "args" not in seen


def test_expect_sha_juga_menolak_di_mode_lain(tmp_path, monkeypatch):
    seen = no_heavy(monkeypatch)
    d = write_data(tmp_path)
    ok = ["--train", str(d), "--output-dir", str(tmp_path / "o"), "--dry-run", "--expect-train-sha256", sha(d)]
    assert tq.main(ok) == 0
    bad = ok[:-1] + ["1" * 64]
    assert tq.main(bad) == tq.EXIT_REFUSED and seen["tok"] == 1


def test_gerbang_lama_tidak_berubah(tmp_path, monkeypatch):
    seen = no_heavy(monkeypatch)
    d = write_data(tmp_path)
    base = ["--train", str(d), "--output-dir", str(tmp_path / "o")]
    assert tq.main(base) == tq.EXIT_REFUSED
    assert tq.main(base + ["--smoke"]) == tq.EXIT_REFUSED
    assert tq.main(base + ["--smoke", "--dry-run", "--confirm-smoke-only-no-training"]) == tq.EXIT_REFUSED
    assert "args" not in seen
    assert tq.main(base + ["--confirm-phase1-gate-cleared"]) == 0


# ------------------------------------------------------------------ pembantu murni
def test_finite_number():
    assert tq.finite_number(1) and tq.finite_number(0.5) and tq.finite_number(-2.0)
    for bad in (float("nan"), float("inf"), -math.inf, True, None, "1.0"):
        assert not tq.finite_number(bad)


def test_describe_adapter_files(tmp_path):
    assert tq.describe_adapter_files(tmp_path) == []
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"abcd")
    (tmp_path / "lain.txt").write_text("x", encoding="utf-8")
    got = tq.describe_adapter_files(tmp_path)
    assert [f["name"] for f in got] == ["adapter_config.json", "adapter_model.safetensors"]
    assert got[1]["bytes"] == 4 and got[1]["sha256"] == hashlib.sha256(b"abcd").hexdigest()


GOOD_FILES = [{"name": "adapter_model.safetensors", "bytes": 10, "sha256": "x"}]


def hist(losses, grad=1.0):
    return [{"loss": v, "grad_norm": grad} for v in losses] + [{"train_loss": 1.0}]


def summ(log=None, step=3, steps=3, files=GOOD_FILES):
    return tq.summarize_pipeline_check(hist([2.0, 1.9, 1.8]) if log is None else log, step, steps, 12.345, 6.5, files)


def test_ringkasan_ok():
    s = summ()
    assert s["ok"] is True and s["problems"] == []
    assert s["losses"] == [2.0, 1.9, 1.8] and s["grad_norms"] == [1.0, 1.0, 1.0]
    assert s["seconds"] == 12.3 and s["cuda_max_memory_allocated_gib"] == 6.5
    assert s["steps_requested"] == 3 and s["global_step"] == 3 and s["adapter_files"] == GOOD_FILES


@pytest.mark.parametrize("kw, text", [
    ({"step": 2}, "global_step"),
    ({"step": None}, "global_step"),
    ({"log": hist([2.0, 1.9])}, "jumlah loss"),
    ({"log": hist([2.0, 1.9, 1.8, 1.7])}, "jumlah loss"),
    ({"log": hist([2.0, float("nan"), 1.8])}, "loss tidak finite"),
    ({"log": hist([2.0, float("inf"), 1.8])}, "loss tidak finite"),
    ({"log": hist([2.0, True, 1.8])}, "loss tidak finite"),
    ({"log": hist([2.0, 1.9, 1.8], grad=float("nan"))}, "grad_norm"),
    ({"files": []}, "adapter"),
    ({"files": [{"name": "adapter_model.safetensors", "bytes": 0, "sha256": "x"}]}, "adapter"),
    ({"files": [{"name": "adapter_config.json", "bytes": 5, "sha256": "x"}]}, "adapter"),
])
def test_ringkasan_mendeteksi_tiap_masalah(kw, text):
    s = summ(**kw)
    assert s["ok"] is False and any(text in p for p in s["problems"])


def test_ringkasan_adapter_satu_byte_sudah_cukup():
    assert summ(files=[{"name": "adapter_model.bin", "bytes": 1, "sha256": "x"}])["ok"] is True


def test_ringkasan_tanpa_grad_norm_tetap_ok_dan_tanpa_loss_gagal():
    log = [{"loss": 2.0}, {"loss": 1.9}, {"loss": 1.8}]
    assert summ(log=log)["ok"] is True and summ(log=log)["grad_norms"] == [None] * 3
    s = summ(log=[{"train_loss": 1.0}], steps=1, step=1)
    assert s["ok"] is False and any("loss tidak finite atau tidak ada" in p for p in s["problems"])


# ------------------------------------------------------------------ run_training dengan objek palsu
class FakeTensor:
    def __init__(self, v):
        self.v = v

    def tolist(self):
        return self.v


class FakeParam:
    def __init__(self, dtype, requires_grad=True, n=10):
        self.dtype, self.requires_grad, self._n = dtype, requires_grad, n

    def numel(self):
        return self._n


class FakeModel:
    def __init__(self, params):
        self._params = params
        self.config = types.SimpleNamespace(use_cache=True)

    def enable_input_require_grads(self):
        pass

    def named_parameters(self):
        return list(self._params)

    def parameters(self):
        return [p for _, p in self._params]


@dataclasses.dataclass
class Cfg:
    output_dir: str = ""
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    num_train_epochs: float = 1.0
    learning_rate: float = 1e-3
    lr_scheduler_type: str = "linear"
    warmup_steps: int = 0
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    fp16: bool = False
    bf16: bool = False
    optim: str = "adamw"
    gradient_checkpointing: bool = False
    gradient_checkpointing_kwargs: dict = None
    logging_steps: int = 500
    save_strategy: str = "steps"
    save_total_limit: int = None
    report_to: str = "all"
    seed: int = 0
    data_seed: int = 0
    remove_unused_columns: bool = True
    packing: bool = False
    max_length: int = 0
    eval_strategy: str = "no"
    max_steps: int = -1


@dataclasses.dataclass
class CfgNoMaxSteps(Cfg):
    pass


del CfgNoMaxSteps.__dataclass_fields__["max_steps"]


class FakeDataset:
    def __init__(self, rows):
        self.rows, self.column_names = rows, (list(rows[0]) if rows else [])

    @classmethod
    def from_list(cls, rows):
        return cls(rows)


def install(monkeypatch, calls, cfg=Cfg, losses=(2.0, 1.9, 1.8), global_step=3, write_adapter=True, grad=1.0):
    torch = types.ModuleType("torch")
    torch.float16, torch.float32, torch.long = "float16", "float32", "long"
    torch.cuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                                       max_memory_allocated=lambda: int(5.123456 * 2 ** 30))
    torch.tensor = lambda v, dtype=None: FakeTensor(v)
    tr = types.ModuleType("transformers")
    tr.__version__ = "5.20.2"
    tr.Qwen3ForCausalLM = object
    tr.set_seed = lambda s: None
    tr.BitsAndBytesConfig = lambda **kw: kw

    class AutoModel:
        @staticmethod
        def from_pretrained(name, **kw):
            return FakeModel([("base.w", FakeParam("float16", False, 1000))])
    tr.AutoModelForCausalLM = AutoModel
    ds = types.ModuleType("datasets")
    ds.Dataset = FakeDataset
    pf = types.ModuleType("peft")
    pf.LoraConfig = lambda **kw: kw
    pf.get_peft_model = lambda m, c: FakeModel(m.named_parameters() + [("lora.A", FakeParam("float32", True, 5))])

    class FakeTrainer:
        def __init__(self, model, args, train_dataset, eval_dataset, data_collator, processing_class):
            calls["cfg"] = args
            self.collator, self.rows = data_collator, train_dataset.rows
            self.train_dataset = train_dataset
            self.state = types.SimpleNamespace(log_history=[], global_step=0)

        def get_train_dataloader(self):
            return [self.collator(self.rows[:2])]

        def train(self):
            calls["train"] = calls.get("train", 0) + 1
            self.state.log_history = [{"loss": v, "grad_norm": grad} for v in losses] + [{"train_loss": 1.0}]
            self.state.global_step = global_step
            return types.SimpleNamespace(metrics={"train_loss": 1.0})

        def save_model(self, path):
            calls["saved"] = path
            if write_adapter:
                (Path(path) / "adapter_model.safetensors").write_bytes(b"w" * 8)
                (Path(path) / "adapter_config.json").write_text("{}", encoding="utf-8")
    trl = types.ModuleType("trl")
    trl.SFTConfig, trl.SFTTrainer = cfg, FakeTrainer
    for n, m in (("torch", torch), ("transformers", tr), ("datasets", ds), ("peft", pf), ("trl", trl)):
        monkeypatch.setitem(sys.modules, n, m)


def run_pc(monkeypatch, tmp_path, extra=(), **opts):
    calls = {}
    install(monkeypatch, calls, **opts)
    tok = FakeTok()
    ids = tq.check_special_tokens(tok)
    pairs = [{"instruction": f"i{i}", "response": "r", "kind": "c", "source": "x"} for i in range(60)]
    rows, _ = tq.build_rows(tok, pairs, ids, 1000)
    out = tmp_path / "o"
    out.mkdir(exist_ok=True)
    args = tq.build_parser().parse_args(["--train", "x.jsonl", "--output-dir", str(out), "--pipeline-check",
                                         "--confirm-pipeline-check-d33"] + list(extra))
    manifest = {}
    try:
        tq.run_training(args, tok, ids, rows, [], manifest)
    finally:
        calls["manifest"] = manifest
    return manifest, calls


def test_run_pipeline_ok_mengatur_config_melatih_sekali_dan_menyimpan(monkeypatch, tmp_path):
    m, calls = run_pc(monkeypatch, tmp_path)
    cfg = calls["cfg"]
    assert (cfg.max_steps, cfg.save_strategy, cfg.eval_strategy, cfg.logging_steps, cfg.warmup_steps) == (
        3, "no", "no", 1, 1)
    assert cfg.fp16 is True and cfg.optim == "paged_adamw_8bit" and cfg.gradient_checkpointing is True
    assert (cfg.per_device_train_batch_size, cfg.gradient_accumulation_steps, cfg.max_length) == (1, 16, 1024)
    assert calls["train"] == 1 and calls["saved"] == str(tmp_path / "o")
    pc = m["pipeline_check"]
    assert pc["ok"] is True and pc["losses"] == [2.0, 1.9, 1.8] and pc["cuda_max_memory_allocated_gib"] == 5.12
    assert 0 <= pc["seconds"] < 5
    assert {f["name"] for f in pc["adapter_files"]} == {"adapter_model.safetensors", "adapter_config.json"}
    assert m["total_steps"] == 3 and m["warmup_steps"] == 1


def test_run_pipeline_jumlah_langkah_mengikuti_argumen(monkeypatch, tmp_path):
    m, calls = run_pc(monkeypatch, tmp_path, ["--pipeline-steps", "2"], losses=(2.0, 1.9), global_step=2)
    assert calls["cfg"].max_steps == 2 and m["pipeline_check"]["steps_requested"] == 2 and m["total_steps"] == 2


@pytest.mark.parametrize("opts, text", [
    ({"losses": (2.0, float("nan"), 1.8)}, "loss tidak finite"),
    ({"global_step": 1}, "global_step"),
    ({"write_adapter": False}, "adapter"),
    ({"grad": float("inf")}, "grad_norm"),
])
def test_run_pipeline_gagal_dicatat_dan_melempar(monkeypatch, tmp_path, opts, text):
    with pytest.raises(RuntimeError, match="uji alur GAGAL") as e:
        run_pc(monkeypatch, tmp_path, **opts)
    assert text in str(e.value)


def test_run_pipeline_kegagalan_tetap_tercatat_di_manifest(monkeypatch, tmp_path):
    calls = {}
    install(monkeypatch, calls, losses=(float("nan"),) * 3)
    tok = FakeTok()
    ids = tq.check_special_tokens(tok)
    rows, _ = tq.build_rows(tok, [{"instruction": f"i{i}", "response": "r", "kind": "c", "source": "x"}
                                  for i in range(60)], ids, 1000)
    (tmp_path / "o").mkdir()
    args = tq.build_parser().parse_args(["--train", "x", "--output-dir", str(tmp_path / "o"), "--pipeline-check",
                                         "--confirm-pipeline-check-d33"])
    man = {}
    with pytest.raises(RuntimeError):
        tq.run_training(args, tok, ids, rows, [], man)
    assert man["pipeline_check"]["ok"] is False and man["pipeline_check"]["problems"]


def test_run_pipeline_menolak_sftconfig_tanpa_max_steps(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="max_steps"):
        run_pc(monkeypatch, tmp_path, cfg=CfgNoMaxSteps)


def test_mode_lain_tidak_memakai_max_steps_dan_tidak_membuat_ringkasan(monkeypatch, tmp_path):
    calls = {}
    install(monkeypatch, calls)
    tok = FakeTok()
    ids = tq.check_special_tokens(tok)
    rows, _ = tq.build_rows(tok, [{"instruction": f"i{i}", "response": "r", "kind": "c", "source": "x"}
                                  for i in range(60)], ids, 1000)
    (tmp_path / "o").mkdir()
    args = tq.build_parser().parse_args(["--train", "x", "--output-dir", str(tmp_path / "o"),
                                         "--confirm-phase1-gate-cleared"])
    man = {}
    tq.run_training(args, tok, ids, rows, [], man)
    assert calls["cfg"].max_steps == -1 and calls["cfg"].save_strategy == "epoch" and "pipeline_check" not in man
