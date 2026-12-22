"""Tes mode --b2-run dari train_qlora_sft (DECISIONS D34). Logika CPU; torch, transformers, peft dan trl diganti
objek PALSU (mock-only). Tes ini TIDAK memverifikasi perilaku pustaka asli, GPU, memori T4, fp16, bahwa
trainer.evaluate() jalan pada TRL asli, atau bahwa state.max_steps dan state.epoch terisi seperti di tes ini
(itu asumsi tentang pustaka asli): semua itu hanya bisa dilihat dari satu sesi Kaggle nyata yang disetujui
terpisah. Berkas ini berdiri sendiri (tidak mengimpor berkas tes lain)."""
import dataclasses
import hashlib
import json
import math
import os
import re
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_qlora_sft as tq  # noqa: E402
from format_cyber_sft import render_prompt  # noqa: E402

SPECIALS = {tq.IM_START: 9001, tq.IM_END: 9002, tq.ENDOFTEXT: 9003}
REAL_B2_SHA = "6f7b3d5c1290d411fd6cd0e82a0e3c7467f934eeffeafcc1acbdbd386cbb9211"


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


def write_data(tmp_path, n=200, name="t.jsonl"):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps({"prompt": render_prompt(f"i{i}"), "response": "r"})
                           for i in range(n)) + "\n", encoding="utf-8")
    return p


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def b2_args(tmp_path, data, extra=(), confirm=True, epochs="1"):
    a = ["--train", str(data), "--output-dir", str(tmp_path / "o"), "--b2-run"]
    if epochs is not None:
        a += ["--epochs", epochs]
    if confirm:
        a.append("--confirm-b2-d34")
    return a + list(extra)


def no_heavy(monkeypatch, data=None):
    """Tokenizer dan run_training diganti; bila data diberikan, hash yang diizinkan D34 diganti dengan hash data."""
    seen = {"tok": 0}

    def tok(m, r):
        seen["tok"] += 1
        return FakeTok()
    monkeypatch.setattr(tq, "load_tokenizer", tok)

    def run(args, tk, ids, tr, va, manifest):
        seen["args"], seen["val_rows"] = args, len(va)
        manifest["marker"] = 1
    monkeypatch.setattr(tq, "run_training", run)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    if data is not None:
        monkeypatch.setattr(tq, "B2_TRAIN_SHA256", sha(data))
    return seen


# ------------------------------------------------------------------ konstanta dan parser
def test_konstanta_b2_dan_versi():
    assert tq.B2_TRAIN_SHA256 == REAL_B2_SHA
    assert tq.B2_EPOCHS == 1 and tq.__version__ == "0.3.0"
    assert 0 < tq.B2_EPOCH_TOLERANCE < 0.01


def test_flag_b2_mati_secara_bawaan():
    a = tq.build_parser().parse_args(["--train", "x", "--output-dir", "o"])
    assert a.b2_run is False and a.confirm_b2_d34 is False and a.epochs == 3


def test_setiap_argumen_parser_punya_tempat_di_aturan_b2():
    """Argumen baru harus sengaja dimasukkan ke daftar bawaan-saja atau daftar lain; jangan terlewat diam-diam."""
    dests = {a.dest for a in tq.build_parser()._actions if a.dest != "help"}
    handled = set(tq.B2_DEFAULT_ARGS) | {
        "train", "output_dir", "model", "revision", "epochs", "dry_run", "smoke", "confirm_smoke_only_no_training",
        "pipeline_check", "confirm_pipeline_check_d33", "expect_train_sha256", "b2_run", "confirm_b2_d34",
        "confirm_phase1_gate_cleared"}
    assert dests == handled


# ------------------------------------------------------------------ penolakan di main()
def test_b2_ok_menulis_manifest_sendiri_dan_membatasi_satu_gpu(tmp_path, monkeypatch):
    d = write_data(tmp_path)
    seen = no_heavy(monkeypatch, d)
    assert tq.main(b2_args(tmp_path, d)) == 0
    out = tmp_path / "o"
    assert seen["args"].b2_run is True and seen["val_rows"] > 0
    man = json.loads((out / "b2_run_manifest.json").read_text(encoding="utf-8"))
    assert man["mode"] == "b2_run" and man["marker"] == 1 and man["data_files"] == {str(d): sha(d)}
    assert man["script_version"] == "0.3.0" and man["args"]["epochs"] == 1
    for other in ("train_manifest.json", "smoke_manifest.json", "pipeline_check_manifest.json"):
        assert not (out / other).exists()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"


def test_b2_menerima_expect_sha_yang_sama_dengan_hash_yang_diizinkan(tmp_path, monkeypatch):
    d = write_data(tmp_path)
    no_heavy(monkeypatch, d)
    assert tq.main(b2_args(tmp_path, d, ["--expect-train-sha256", sha(d)])) == 0


@pytest.mark.parametrize("kw, text", [
    ({"confirm": False}, "--confirm-b2-d34"),
    ({"epochs": None}, "--epochs"),
    ({"epochs": "0"}, "--epochs"),
    ({"epochs": "2"}, "--epochs"),
    ({"epochs": "3"}, "--epochs"),
    ({"extra": ["--dry-run"]}, "tidak boleh digabung"),
    ({"extra": ["--smoke", "--confirm-smoke-only-no-training"]}, "tidak boleh digabung"),
    ({"extra": ["--pipeline-check", "--confirm-pipeline-check-d33"]}, "tidak boleh digabung"),
    ({"extra": ["--confirm-phase1-gate-cleared"]}, "tidak boleh digabung"),
    ({"extra": ["--model", "Qwen/Qwen3-8B"]}, "model dan revisi"),
    ({"extra": ["--revision", "deadbeef"]}, "model dan revisi"),
    ({"extra": ["--expect-train-sha256", "0" * 64]}, "--expect-train-sha256"),
])
def test_b2_menolak_argumen_yang_tidak_sesuai_sebelum_menyentuh_apa_pun(tmp_path, monkeypatch, capsys, kw, text):
    d = write_data(tmp_path)
    seen = no_heavy(monkeypatch, d)
    assert tq.main(b2_args(tmp_path, d, **kw)) == tq.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "DITOLAK" in err and text in err
    assert seen["tok"] == 0 and "args" not in seen and not (tmp_path / "o").exists()
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


NON_DEFAULT = [
    (["--lr", "1e-4"], "lr"), (["--lora-r", "8"], "lora_r"), (["--lora-alpha", "16"], "lora_alpha"),
    (["--lora-dropout", "0.1"], "lora_dropout"), (["--max-len", "512"], "max_len"),
    (["--val-frac", "0.1"], "val_frac"), (["--seed", "1"], "seed"), (["--batch-size", "2"], "batch_size"),
    (["--grad-accum", "8"], "grad_accum"), (["--warmup-frac", "0.1"], "warmup_frac"),
    (["--system", "x"], "system"), (["--drop-too-long"], "drop_too_long"),
    (["--pipeline-steps", "4"], "pipeline_steps"),
]


@pytest.mark.parametrize("extra, dest", NON_DEFAULT)
def test_b2_menolak_argumen_latih_selain_bawaan_dan_menyebut_namanya(tmp_path, monkeypatch, capsys, extra, dest):
    d = write_data(tmp_path)
    seen = no_heavy(monkeypatch, d)
    assert tq.main(b2_args(tmp_path, d, extra)) == tq.EXIT_REFUSED
    err = capsys.readouterr().err
    assert dest in err and seen["tok"] == 0 and "args" not in seen


def test_b2_menolak_nilai_bawaan_yang_dinyatakan_eksplisit_tidak(tmp_path, monkeypatch):
    d = write_data(tmp_path)
    no_heavy(monkeypatch, d)
    explicit = ["--lr", "2e-4", "--lora-r", "16", "--lora-alpha", "32", "--lora-dropout", "0.05", "--max-len", "1024",
                "--val-frac", "0.05", "--seed", "42", "--batch-size", "1", "--grad-accum", "16",
                "--warmup-frac", "0.03"]
    assert tq.main(b2_args(tmp_path, d, explicit)) == 0


def test_b2_menolak_dua_berkas(tmp_path, monkeypatch, capsys):
    d, d2 = write_data(tmp_path), write_data(tmp_path, name="u.jsonl")
    seen = no_heavy(monkeypatch, d)
    a = b2_args(tmp_path, d)
    a[1:2] = [str(d), str(d2)]
    assert tq.main(a) == tq.EXIT_REFUSED
    assert "tepat satu" in capsys.readouterr().err and seen["tok"] == 0


def test_b2_menolak_berkas_yang_hash_nya_bukan_yang_diizinkan(tmp_path, monkeypatch, capsys):
    d = write_data(tmp_path)
    seen = no_heavy(monkeypatch)  # konstanta TIDAK diganti: hash asli D34 tidak cocok dengan data uji
    assert tq.main(b2_args(tmp_path, d)) == tq.EXIT_REFUSED
    assert "B2_TRAIN_SHA256" in capsys.readouterr().err and seen["tok"] == 0 and "args" not in seen
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_b2_berkas_hilang_exit_3_tanpa_traceback(tmp_path, monkeypatch, capsys):
    d = write_data(tmp_path)
    seen = no_heavy(monkeypatch, d)
    a = b2_args(tmp_path, d)
    a[1] = str(tmp_path / "tidak_ada.jsonl")
    assert tq.main(a) == tq.EXIT_DATA
    assert "Traceback" not in capsys.readouterr().err and seen["tok"] == 0


def test_b2_tanpa_baris_validasi_exit_3(tmp_path, monkeypatch, capsys):
    d = write_data(tmp_path)
    seen = no_heavy(monkeypatch, d)
    monkeypatch.setattr(tq, "split_by_instruction", lambda pairs, vf, seed: (list(pairs), []))
    assert tq.main(b2_args(tmp_path, d)) == tq.EXIT_DATA
    assert "validasi" in capsys.readouterr().err and "args" not in seen


def test_flag_konfirmasi_b2_saja_tidak_membuka_training(tmp_path, monkeypatch):
    d = write_data(tmp_path)
    seen = no_heavy(monkeypatch, d)
    a = ["--train", str(d), "--output-dir", str(tmp_path / "o"), "--confirm-b2-d34"]
    assert tq.main(a) == tq.EXIT_REFUSED and "args" not in seen


def test_b2_tidak_mengubah_mode_latih_biasa(tmp_path, monkeypatch):
    d = write_data(tmp_path)
    seen = no_heavy(monkeypatch)
    a = ["--train", str(d), "--output-dir", str(tmp_path / "o"), "--confirm-phase1-gate-cleared"]
    assert tq.main(a) == 0 and seen["args"].b2_run is False
    man = json.loads((tmp_path / "o" / "train_manifest.json").read_text(encoding="utf-8"))
    assert man["mode"] == "train" and not (tmp_path / "o" / "b2_run_manifest.json").exists()


def test_b2_refusal_langsung_ok_dan_pesan_digabung_untuk_beberapa_argumen():
    ok = tq.build_parser().parse_args(["--train", "x", "--output-dir", "o", "--b2-run", "--epochs", "1",
                                       "--confirm-b2-d34"])
    assert tq.b2_refusal(ok) is None
    bad = tq.build_parser().parse_args(["--train", "x", "--output-dir", "o", "--b2-run", "--epochs", "1",
                                        "--confirm-b2-d34", "--lr", "1", "--seed", "3"])
    assert "lr, seed" in tq.b2_refusal(bad)


def test_b2_refusal_langsung_menolak_expect_sha_yang_bukan_hash_diizinkan():
    base = ["--train", "x", "--output-dir", "o", "--b2-run", "--epochs", "1", "--confirm-b2-d34"]
    ok = tq.build_parser().parse_args(base + ["--expect-train-sha256", tq.B2_TRAIN_SHA256])
    assert tq.b2_refusal(ok) is None
    bad = tq.build_parser().parse_args(base + ["--expect-train-sha256", "0" * 64])
    assert "--expect-train-sha256" in tq.b2_refusal(bad)


# ------------------------------------------------------------------ ringkasan murni
GOOD_FILES = [{"name": "adapter_model.safetensors", "bytes": 10, "sha256": "x"}]


def hist(losses, grad=1.0):
    return [{"loss": v, "grad_norm": grad} for v in losses] + [{"train_loss": 1.0}, {"eval_loss": 9.0}]


def summ(log=None, step=3, planned=3, epoch=1.0, files=GOOD_FILES, before=2.5, after=2.1, err=None):
    return tq.summarize_b2_run(hist([2.0, 1.9, 1.8]) if log is None else log, step, planned, epoch, 12.345, 6.5,
                               files, before, after, err)


def test_ringkasan_b2_ok():
    s = summ()
    assert s["ok"] is True and s["problems"] == []
    assert s["losses"] == [2.0, 1.9, 1.8] and s["grad_norms"] == [1.0, 1.0, 1.0]
    assert s["steps_planned_by_trainer"] == 3 and s["global_step"] == 3 and s["epoch"] == 1.0
    assert s["validation_loss_before"] == 2.5 and s["validation_loss_after"] == 2.1
    assert s["validation_loss_change"] == pytest.approx(-0.4)
    assert s["seconds"] == 12.3 and s["cuda_max_memory_allocated_gib"] == 6.5 and s["adapter_files"] == GOOD_FILES


def test_ringkasan_b2_validation_loss_naik_dilaporkan_bukan_dianggap_gagal():
    s = summ(before=2.0, after=2.2)
    assert s["ok"] is True and s["validation_loss_change"] == pytest.approx(0.2)


@pytest.mark.parametrize("kw, text", [
    ({"step": 2}, "global_step 2 !="),
    ({"step": 4}, "global_step 4 !="),
    ({"step": None}, "global_step"),
    ({"planned": None}, "tidak tercatat"),
    ({"planned": 0}, "tidak tercatat"),
    ({"planned": True}, "tidak tercatat"),
    ({"planned": 3.0}, "tidak tercatat"),
    ({"epoch": 0.99}, "epoch belum lengkap"),
    ({"epoch": None}, "epoch belum lengkap"),
    ({"epoch": float("nan")}, "epoch belum lengkap"),
    ({"log": hist([2.0, 1.9])}, "jumlah loss"),
    ({"log": hist([2.0, 1.9, 1.8, 1.7])}, "jumlah loss"),
    ({"log": hist([2.0, float("nan"), 1.8])}, "loss tidak finite"),
    ({"log": hist([2.0, float("inf"), 1.8])}, "loss tidak finite"),
    ({"log": hist([2.0, True, 1.8])}, "loss tidak finite"),
    ({"log": hist([2.0, 1.9, 1.8], grad=float("nan"))}, "grad_norm"),
    ({"log": hist([2.0, 1.9, 1.8], grad=float("inf"))}, "grad_norm"),
    ({"log": hist([2.0, 1.9, 1.8], grad=None)}, "tidak tercatat"),
    ({"files": []}, "adapter"),
    ({"files": [{"name": "adapter_model.safetensors", "bytes": 0, "sha256": "x"}]}, "adapter"),
    ({"files": [{"name": "adapter_config.json", "bytes": 5, "sha256": "x"}]}, "adapter"),
    ({"before": None}, "sebelum training"),
    ({"before": float("nan")}, "sebelum training"),
    ({"after": None}, "sesudah training"),
    ({"after": float("inf")}, "sesudah training"),
    ({"after": None, "err": "RuntimeError: boom"}, "evaluasi sesudah training gagal: RuntimeError: boom"),
])
def test_ringkasan_b2_mendeteksi_tiap_masalah(kw, text):
    s = summ(**kw)
    assert s["ok"] is False and any(text in p for p in s["problems"]), s["problems"]


def test_ringkasan_b2_perubahan_validation_loss_none_bila_salah_satu_tidak_finite():
    assert summ(after=None)["validation_loss_change"] is None
    assert summ(before=float("nan"))["validation_loss_change"] is None


def test_ringkasan_b2_epoch_dalam_toleransi_dianggap_lengkap():
    assert summ(epoch=1.0 - tq.B2_EPOCH_TOLERANCE / 2)["ok"] is True
    assert summ(epoch=1.0 - tq.B2_EPOCH_TOLERANCE * 2)["ok"] is False


def test_ringkasan_b2_error_evaluasi_sesudah_tidak_dihitung_dua_kali():
    s = summ(after=None, err="X: y")
    assert sum("sesudah training" in p for p in s["problems"]) == 1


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


def cfg_without(name):
    cls = dataclasses.make_dataclass("CfgWithout", [(f.name, f.type, f) for f in dataclasses.fields(Cfg)
                                                    if f.name != name])
    return cls


class FakeDataset:
    def __init__(self, rows):
        self.rows, self.column_names = rows, (list(rows[0]) if rows else [])

    @classmethod
    def from_list(cls, rows):
        return cls(rows)


GIB = 2 ** 30


def install(monkeypatch, calls, cfg=Cfg, losses=(2.0, 1.9, 1.8), global_step=3, planned=3, epoch=1.0,
            write_adapter=True, grad=1.0, evals=(2.5, 2.1), peaks=(1, 2, 3)):
    """evals: nilai eval_loss per panggilan evaluate(); None -> {} (tanpa eval_loss); Exception -> dilempar.
    peaks: GiB yang dikembalikan max_memory_allocated pada panggilan ke-1, ke-2, ... (terakhir diulang)."""
    calls["events"] = []
    peak_iter = iter(peaks)
    last = {"v": peaks[-1]}

    def peak():
        last["v"] = next(peak_iter, last["v"])
        return int(last["v"] * GIB)
    torch = types.ModuleType("torch")
    torch.float16, torch.float32, torch.long = "float16", "float32", "long"
    torch.cuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 1, max_memory_allocated=peak)
    torch.tensor = lambda v, dtype=None: FakeTensor(v)
    tr = types.ModuleType("transformers")
    tr.__version__ = "5.20.2"
    tr.Qwen3ForCausalLM = object
    tr.set_seed = lambda s: None
    tr.BitsAndBytesConfig = lambda **kw: kw

    class AutoModel:
        @staticmethod
        def from_pretrained(name, **kw):
            calls["loaded"] = True
            return FakeModel([("base.w", FakeParam("float16", False, 1000))])
    tr.AutoModelForCausalLM = AutoModel
    ds = types.ModuleType("datasets")
    ds.Dataset = FakeDataset
    pf = types.ModuleType("peft")
    pf.LoraConfig = lambda **kw: kw
    pf.get_peft_model = lambda m, c: FakeModel(m.named_parameters() + [("lora.A", FakeParam("float32", True, 5))])
    eval_iter = iter(evals)

    class FakeTrainer:
        def __init__(self, model, args, train_dataset, eval_dataset, data_collator, processing_class):
            calls["cfg"] = args
            calls["eval_rows"] = None if eval_dataset is None else len(eval_dataset.rows)
            self.collator, self.rows = data_collator, train_dataset.rows
            self.train_dataset = train_dataset
            # seperti HF: state.max_steps dan state.epoch baru terisi sesudah train()
            self.state = types.SimpleNamespace(log_history=[], global_step=0, max_steps=0, epoch=0.0)

        def get_train_dataloader(self):
            return [self.collator(self.rows[:2])]

        def evaluate(self):
            calls["events"].append("evaluate")
            v = next(eval_iter)
            if isinstance(v, Exception):
                raise v
            m = {} if v is None else {"eval_loss": v}
            self.state.log_history.append({"eval_loss": v, "epoch": self.state.epoch})
            return {**m, "eval_runtime": 1.0}

        def train(self):
            calls["events"].append("train")
            calls["train"] = calls.get("train", 0) + 1
            self.state.log_history = [{"loss": v, "grad_norm": grad} for v in losses] + [{"train_loss": 1.0}]
            self.state.global_step, self.state.max_steps, self.state.epoch = global_step, planned, epoch
            return types.SimpleNamespace(metrics={"train_loss": 1.0})

        def save_model(self, path):
            calls["events"].append("save")
            calls["saved"] = path
            if write_adapter:
                (Path(path) / "adapter_model.safetensors").write_bytes(b"w" * 8)
                (Path(path) / "adapter_config.json").write_text("{}", encoding="utf-8")

    class SaveTok(FakeTok):
        def save_pretrained(self, path):
            calls["events"].append("save_tokenizer")
    calls["tok_class"] = SaveTok
    trl = types.ModuleType("trl")
    trl.SFTConfig, trl.SFTTrainer = cfg, FakeTrainer
    for n, m in (("torch", torch), ("transformers", tr), ("datasets", ds), ("peft", pf), ("trl", trl)):
        monkeypatch.setitem(sys.modules, n, m)


B2_FLAGS = ["--b2-run", "--confirm-b2-d34", "--epochs", "1"]


def run_b2(monkeypatch, tmp_path, extra=B2_FLAGS, n_val=10, **opts):
    calls = {}
    install(monkeypatch, calls, **opts)
    tok = calls["tok_class"]()
    ids = tq.check_special_tokens(tok)
    pairs = [{"instruction": f"i{i}", "response": "r", "kind": "c", "source": "x"} for i in range(60 + n_val)]
    rows, _ = tq.build_rows(tok, pairs[:60], ids, 1000)
    val, _ = tq.build_rows(tok, pairs[60:], ids, 1000) if n_val else ([], 0)
    out = tmp_path / "o"
    out.mkdir(exist_ok=True)
    args = tq.build_parser().parse_args(["--train", "x.jsonl", "--output-dir", str(out)] + list(extra))
    manifest = {}
    try:
        tq.run_training(args, tok, ids, rows, val, manifest)
    finally:
        calls["manifest"] = manifest
    return manifest, calls


def test_run_b2_ok_urutan_evaluasi_train_simpan_evaluasi(monkeypatch, tmp_path):
    m, calls = run_b2(monkeypatch, tmp_path)
    assert calls["events"] == ["evaluate", "train", "save", "save_tokenizer", "evaluate"]
    assert calls["train"] == 1 and calls["saved"] == str(tmp_path / "o") and calls["eval_rows"] == 10
    b = m["b2_run"]
    assert b["ok"] is True and b["problems"] == []
    assert (b["validation_loss_before"], b["validation_loss_after"]) == (2.5, 2.1)
    assert b["validation_loss_change"] == pytest.approx(-0.4)
    assert b["steps_planned_by_trainer"] == 3 and b["global_step"] == 3 and b["epoch"] == 1.0
    assert b["losses"] == [2.0, 1.9, 1.8] and {f["name"] for f in b["adapter_files"]} == {
        "adapter_model.safetensors", "adapter_config.json"}
    assert m["b2_validation_before"]["eval_loss"] == 2.5 and m["b2_validation_after"]["eval_loss"] == 2.1
    assert m["train_metrics"] == {"train_loss": 1.0}


def test_run_b2_konfigurasi_evaluasi_dan_checkpoint_mati_tanpa_max_steps(monkeypatch, tmp_path):
    _, calls = run_b2(monkeypatch, tmp_path)
    cfg = calls["cfg"]
    assert (cfg.save_strategy, cfg.eval_strategy, cfg.logging_steps) == ("no", "no", 1)
    assert cfg.num_train_epochs == 1 and cfg.max_steps == -1
    assert cfg.fp16 is True and cfg.bf16 is False and cfg.optim == "paged_adamw_8bit"
    assert cfg.gradient_checkpointing is True and cfg.packing is False and cfg.max_length == 1024
    assert (cfg.per_device_train_batch_size, cfg.gradient_accumulation_steps, cfg.learning_rate) == (1, 16, 2e-4)


def test_run_b2_langkah_yang_direncanakan_diambil_dari_trainer_bukan_dihitung_sendiri(monkeypatch, tmp_path):
    # 60 baris latih, 1 x 16 per langkah: hitungan sendiri = 4 langkah; trainer merencanakan 3 dan menjalankan 3
    m, _ = run_b2(monkeypatch, tmp_path)
    assert m["steps_per_epoch"] == 4 and m["b2_run"]["steps_planned_by_trainer"] == 3 and m["b2_run"]["ok"] is True


def test_run_b2_memori_puncak_dicatat_sesudah_train_dan_sesudah_evaluasi(monkeypatch, tmp_path):
    m, _ = run_b2(monkeypatch, tmp_path, peaks=(1, 5, 6))
    assert m["cuda_max_memory_allocated_gib"] == 1.0  # pemeriksaan batch sebelum training (perilaku lama)
    assert m["b2_run"]["cuda_max_memory_allocated_gib"] == 5.0
    assert m["cuda_max_memory_allocated_gib_after_eval"] == 6.0


@pytest.mark.parametrize("first", [float("nan"), None, RuntimeError("eval rusak")])
def test_run_b2_evaluasi_awal_gagal_tidak_melatih_dan_tidak_menyimpan(monkeypatch, tmp_path, first):
    calls = {}
    install(monkeypatch, calls, evals=(first, 2.1))
    tok = calls["tok_class"]()
    ids = tq.check_special_tokens(tok)
    pairs = [{"instruction": f"i{i}", "response": "r", "kind": "c", "source": "x"} for i in range(70)]
    rows, _ = tq.build_rows(tok, pairs[:60], ids, 1000)
    val, _ = tq.build_rows(tok, pairs[60:], ids, 1000)
    (tmp_path / "o").mkdir()
    args = tq.build_parser().parse_args(["--train", "x", "--output-dir", str(tmp_path / "o")] + B2_FLAGS)
    man = {}
    with pytest.raises(RuntimeError):
        tq.run_training(args, tok, ids, rows, val, man)
    assert calls["events"] == ["evaluate"] and "train" not in calls and "saved" not in calls
    assert not list((tmp_path / "o").iterdir())
    if first is None or (isinstance(first, float) and math.isnan(first)):
        assert "b2_validation_before" in man and "b2_run" not in man


@pytest.mark.parametrize("opts, text", [
    ({"global_step": 2}, "global_step"),
    ({"planned": 4}, "global_step"),
    ({"epoch": 0.9}, "epoch belum lengkap"),
    ({"losses": (2.0, float("nan"), 1.8)}, "loss tidak finite"),
    ({"losses": (2.0, 1.9)}, "jumlah loss"),
    ({"grad": float("inf")}, "grad_norm"),
    ({"grad": None}, "grad_norm"),
    ({"write_adapter": False}, "adapter"),
    ({"evals": (2.5, float("nan"))}, "sesudah training"),
    ({"evals": (2.5, None)}, "sesudah training"),
    ({"evals": (2.5, ValueError("eval kedua rusak"))}, "evaluasi sesudah training gagal: ValueError: eval kedua rusak"),
])
def test_run_b2_kegagalan_dicatat_dan_melempar(monkeypatch, tmp_path, opts, text):
    with pytest.raises(RuntimeError, match="run B2 GAGAL") as e:
        run_b2(monkeypatch, tmp_path, **opts)
    assert text in str(e.value)


def test_run_b2_kegagalan_evaluasi_kedua_tidak_menghilangkan_adapter_dan_tercatat(monkeypatch, tmp_path):
    man = {}
    calls = {}
    install(monkeypatch, calls, evals=(2.5, ValueError("eval kedua rusak")))
    tok = calls["tok_class"]()
    ids = tq.check_special_tokens(tok)
    pairs = [{"instruction": f"i{i}", "response": "r", "kind": "c", "source": "x"} for i in range(70)]
    rows, _ = tq.build_rows(tok, pairs[:60], ids, 1000)
    val, _ = tq.build_rows(tok, pairs[60:], ids, 1000)
    (tmp_path / "o").mkdir()
    args = tq.build_parser().parse_args(["--train", "x", "--output-dir", str(tmp_path / "o")] + B2_FLAGS)
    with pytest.raises(RuntimeError, match="run B2 GAGAL"):
        tq.run_training(args, tok, ids, rows, val, man)
    assert (tmp_path / "o" / "adapter_model.safetensors").is_file()
    b = man["b2_run"]
    assert b["ok"] is False and b["validation_loss_before"] == 2.5 and b["validation_loss_after"] is None
    assert b["adapter_files"] and "b2_validation_after" not in man


def test_run_b2_tidak_memuat_model_bila_tanpa_validasi(monkeypatch, tmp_path):
    calls = {}
    install(monkeypatch, calls)
    tok = calls["tok_class"]()
    ids = tq.check_special_tokens(tok)
    rows, _ = tq.build_rows(tok, [{"instruction": f"i{i}", "response": "r", "kind": "c", "source": "x"}
                                  for i in range(60)], ids, 1000)
    (tmp_path / "o").mkdir()
    args = tq.build_parser().parse_args(["--train", "x", "--output-dir", str(tmp_path / "o")] + B2_FLAGS)
    with pytest.raises(SystemExit):
        tq.run_training(args, tok, ids, rows, [], {})
    assert "loaded" not in calls and "train" not in calls


@pytest.mark.parametrize("extra", [["--smoke"], ["--pipeline-check"]])
def test_run_b2_menolak_digabung_dengan_smoke_atau_pipeline_check_langsung(monkeypatch, tmp_path, extra):
    with pytest.raises(SystemExit, match="tidak boleh digabung"):
        run_b2(monkeypatch, tmp_path, extra=B2_FLAGS + extra)


@pytest.mark.parametrize("missing", ["save_strategy", "eval_strategy", "logging_steps"])
def test_run_b2_menolak_sftconfig_tanpa_field_yang_mengatur_evaluasi_dan_checkpoint(monkeypatch, tmp_path, missing):
    with pytest.raises(SystemExit, match=missing):
        run_b2(monkeypatch, tmp_path, cfg=cfg_without(missing))


def test_mode_latih_biasa_tidak_memanggil_evaluate_dan_konfigurasi_lama_tetap(monkeypatch, tmp_path):
    m, calls = run_b2(monkeypatch, tmp_path, extra=["--confirm-phase1-gate-cleared"])
    assert calls["events"] == ["train", "save", "save_tokenizer"]
    cfg = calls["cfg"]
    assert (cfg.save_strategy, cfg.eval_strategy, cfg.logging_steps, cfg.max_steps) == ("epoch", "epoch", 5, -1)
    assert cfg.num_train_epochs == 3
    assert "b2_run" not in m and "b2_validation_before" not in m


def test_run_training_tanpa_atribut_b2_run_diperlakukan_sebagai_bukan_b2(monkeypatch, tmp_path):
    """Pemanggil lama dapat membuat Namespace sendiri tanpa b2_run; itu harus tetap berjalan seperti sebelumnya."""
    calls = {}
    install(monkeypatch, calls)
    tok = calls["tok_class"]()
    ids = tq.check_special_tokens(tok)
    pairs = [{"instruction": f"i{i}", "response": "r", "kind": "c", "source": "x"} for i in range(70)]
    rows, _ = tq.build_rows(tok, pairs[:60], ids, 1000)
    val, _ = tq.build_rows(tok, pairs[60:], ids, 1000)
    (tmp_path / "o").mkdir()
    args = tq.build_parser().parse_args(["--train", "x", "--output-dir", str(tmp_path / "o"),
                                         "--confirm-phase1-gate-cleared"])
    del args.b2_run
    man = {}
    tq.run_training(args, tok, ids, rows, val, man)
    assert calls["events"] == ["train", "save", "save_tokenizer"] and "b2_run" not in man


def test_pipeline_check_tidak_terpengaruh_b2(monkeypatch, tmp_path):
    m, calls = run_b2(monkeypatch, tmp_path, extra=["--pipeline-check", "--confirm-pipeline-check-d33"])
    assert calls["events"] == ["train", "save", "save_tokenizer"] and "b2_run" not in m
    assert m["pipeline_check"]["ok"] is True and calls["cfg"].max_steps == 3
