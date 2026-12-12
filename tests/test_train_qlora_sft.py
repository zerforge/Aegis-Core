"""Tes train_qlora_sft (logika CPU). Tokenizer palsu; tanpa jaringan, tanpa GPU.
Yang TIDAK diuji di sini: pemuatan model 4-bit, peft, SFTTrainer, training (butuh GPU Kaggle)."""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_qlora_sft as tq  # noqa: E402
from format_cyber_sft import render_prompt  # noqa: E402

SPECIALS = {tq.IM_START: 9001, tq.IM_END: 9002, tq.ENDOFTEXT: 9003}
_SPLIT = re.compile("(" + "|".join(re.escape(s) for s in SPECIALS) + ")")


class FakeTok:
    """Karakter -> ord(); token khusus -> satu id. Meniru sifat yang dipakai skrip."""
    unk_token_id = 0
    pad_token_id = None

    def __init__(self, specials=None):
        self.specials = dict(SPECIALS if specials is None else specials)

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        out = []
        for part in re.split("(" + "|".join(re.escape(s) for s in self.specials) + ")", text):
            if not part:
                continue
            out.extend([self.specials[part]] if part in self.specials else [ord(c) for c in part])
        return {"input_ids": out}

    def convert_tokens_to_ids(self, tok):
        return self.specials.get(tok, self.unk_token_id)


def pair(ins="Jelaskan CVE-1.", resp="Itu kerentanan.", kind="contrast"):
    return {"instruction": ins, "response": resp, "kind": kind, "source": "x"}


def ids_of(tok=None):
    return tq.check_special_tokens(tok or FakeTok())


# ------------------------------------------------------------------ format
def test_recover_instruction_kebalikan_render_prompt_termasuk_multibaris():
    for ins in ("Halo", "baris1\nbaris2", "teks ### Assistant:\nsisipan"):
        assert tq.recover_instruction(render_prompt(ins)) == ins


@pytest.mark.parametrize("bad", ["Halo", "### User:\nx", "x\n### Assistant:\n", "### User:\n\n### Assistant:\n",
                                 "### User:\n   \n### Assistant:\n", None, 5])
def test_recover_instruction_menolak_bentuk_lain(bad):
    with pytest.raises(ValueError):
        tq.recover_instruction(bad)


def test_render_chatml_persis():
    assert tq.render_chatml_prompt("Q") == "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n"
    assert tq.render_chatml_prompt("Q", system="S") == (
        "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n")
    assert tq.render_chatml_completion("A") == "A<|im_end|>"


# ------------------------------------------------------------------ token khusus
def test_special_tokens_ok_dan_pad_default_endoftext():
    ids = ids_of()
    assert ids == {"im_start": 9001, "im_end": 9002, "endoftext": 9003, "pad": 9003}


def test_special_tokens_menolak_token_tak_ada_di_vocab():
    with pytest.raises(ValueError, match="vocab"):
        tq.check_special_tokens(FakeTok({tq.IM_START: 9001, tq.ENDOFTEXT: 9003}))


def test_special_tokens_menolak_im_end_bukan_satu_token():
    class Split(FakeTok):
        def __call__(self, text, add_special_tokens=False):
            if text == tq.IM_END:
                return {"input_ids": [1, 2, 3]}
            return super().__call__(text, add_special_tokens)
    with pytest.raises(ValueError, match="satu token"):
        tq.check_special_tokens(Split())


def test_special_tokens_menolak_pad_sama_dengan_im_end():
    t = FakeTok()
    t.pad_token_id = 9002
    with pytest.raises(ValueError, match="pad"):
        tq.check_special_tokens(t)


# ------------------------------------------------------------------ encode dan masking
def test_encode_pair_label_prompt_di_mask_respons_dan_im_end_disupervisi():
    tok, ids = FakeTok(), ids_of()
    r = tq.encode_pair(tok, pair("Q", "ab"), ids, 100)
    p = tok(tq.render_chatml_prompt("Q"))["input_ids"]
    assert r["input_ids"] == p + [ord("a"), ord("b"), 9002]
    assert r["labels"] == [-100] * len(p) + [ord("a"), ord("b"), 9002]


def test_encode_pair_terlalu_panjang_none_dan_batas_tepat_lolos():
    tok, ids = FakeTok(), ids_of()
    n = len(tq.encode_pair(tok, pair("Q", "ab"), ids, 1000)["input_ids"])
    assert tq.encode_pair(tok, pair("Q", "ab"), ids, n) is not None
    assert tq.encode_pair(tok, pair("Q", "ab"), ids, n - 1) is None


def test_build_rows_gagal_tanpa_drop_dan_menghitung_dengan_drop():
    tok, ids = FakeTok(), ids_of()
    ps = [pair("Q", "a"), pair("Q2", "x" * 500)]
    with pytest.raises(ValueError, match="max-len"):
        tq.build_rows(tok, ps, ids, 100)
    rows, dropped = tq.build_rows(tok, ps, ids, 100, drop_too_long=True)
    assert len(rows) == 1 and dropped == 1
    with pytest.raises(ValueError, match="tidak ada baris"):
        tq.build_rows(tok, [pair("Q2", "x" * 500)], ids, 100, drop_too_long=True)


def test_check_rows_masking_lulus_dan_mendeteksi_tiap_pelanggaran():
    tok, ids = FakeTok(), ids_of()
    good = tq.encode_pair(tok, pair(), ids, 1000)
    assert tq.check_rows_masking([good], ids)

    def mutate(**kw):
        r = {"input_ids": list(good["input_ids"]), "labels": list(good["labels"])}
        r.update(kw)
        return r
    n = len(good["labels"])
    cases = {
        "prompt ikut": mutate(labels=list(good["input_ids"])),
        "tak ada sup": mutate(labels=[-100] * n),
        "label beda": mutate(labels=good["labels"][:-2] + [1, 9002]),
        "tak kontigu": mutate(labels=[good["input_ids"][0]] + good["labels"][1:]),
        "akhir bukan im_end": mutate(labels=good["labels"][:-1] + [5]),
        "panjang beda": mutate(labels=good["labels"][:-1]),
    }
    for name, row in cases.items():
        with pytest.raises(ValueError):
            tq.check_rows_masking([row], ids)


def test_boundary_mismatches_nol_untuk_tokenizer_palsu_dan_terdeteksi_bila_menggabung():
    class Merge(FakeTok):  # menggabungkan "\n" + huruf awal respons hanya pada teks gabungan
        def __call__(self, text, add_special_tokens=False):
            out = super().__call__(text, add_special_tokens)["input_ids"]
            if "assistant\nZ" in text:
                out = [7777] + out[-5:]
            return {"input_ids": out}
    assert tq.boundary_mismatches(FakeTok(), [pair("Q", "Zebra")]) == 0
    assert tq.boundary_mismatches(Merge(), [pair("Q", "Zebra")]) == 1


# ------------------------------------------------------------------ split
def test_split_deterministik_duplikat_instruksi_satu_sisi_dan_disjoint():
    ps = [pair(f"ins{i}", "r") for i in range(400)] * 3
    tr, va = tq.split_by_instruction(ps, 0.1, seed=1)
    assert len(tr) + len(va) == len(ps)
    assert {p["instruction"] for p in tr}.isdisjoint({p["instruction"] for p in va})
    assert all(sum(p["instruction"] == f"ins{i}" for p in va) in (0, 3) for i in range(400))
    assert 0.04 < len(va) / len(ps) < 0.16
    assert tq.split_by_instruction(ps, 0.1, seed=1) == (tr, va)
    assert tq.split_by_instruction(ps, 0.1, seed=2)[1] != va


def test_split_nol_dan_batas_tidak_valid():
    ps = [pair(f"i{i}", "r") for i in range(20)]
    assert tq.split_by_instruction(ps, 0.0, 1) == (ps, [])
    for bad in (-0.1, 1.0, 2):
        with pytest.raises(ValueError):
            tq.split_by_instruction(ps, bad, 1)


# ------------------------------------------------------------------ collator dan batch
def test_pad_batch_pad_kanan_label_minus100_mask_nol():
    b = tq.pad_batch([{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
                      {"input_ids": [4], "labels": [4]}], pad_id=9)
    assert b["input_ids"] == [[1, 2, 3], [4, 9, 9]]
    assert b["labels"] == [[-100, 2, 3], [4, -100, -100]]
    assert b["attention_mask"] == [[1, 1, 1], [1, 0, 0]]
    with pytest.raises(ValueError):
        tq.pad_batch([], 0)
    with pytest.raises(ValueError):
        tq.pad_batch([{"input_ids": [1, 2], "labels": [1]}], 0)


def test_collator_tensor_dtype_long():
    torch = pytest.importorskip("torch")
    out = tq.ResponseOnlyCollator(9)([{"input_ids": [1, 2], "labels": [-100, 2], "extra": 1},
                                      {"input_ids": [3], "labels": [3]}])
    assert set(out) == {"input_ids", "labels", "attention_mask"}
    assert all(v.dtype == torch.long for v in out.values())
    assert out["labels"].tolist() == [[-100, 2], [3, -100]]


def test_check_batch_masking_lulus_dan_mendeteksi_pelanggaran():
    tok, ids = FakeTok(), ids_of()
    rows = [tq.encode_pair(tok, pair("Q", "ab"), ids, 1000), tq.encode_pair(tok, pair("QQQ", "abcd"), ids, 1000)]
    b = tq.pad_batch(rows, ids["pad"])
    assert tq.check_batch_masking(b["input_ids"], b["labels"], b["attention_mask"], ids)

    def bad(fn):
        x = [list(r) for r in b["input_ids"]]
        y = [list(r) for r in b["labels"]]
        a = [list(r) for r in b["attention_mask"]]
        fn(x, y, a)
        with pytest.raises(ValueError):
            tq.check_batch_masking(x, y, a, ids)
    bad(lambda x, y, a: y[0].__setitem__(0, x[0][0]))                 # prompt ikut disupervisi
    bad(lambda x, y, a: y[0].__setitem__(-1, x[0][-1]))               # padding disupervisi
    bad(lambda x, y, a: y.__setitem__(0, [-100] * len(y[0])))         # tak ada supervisi
    bad(lambda x, y, a: x[1].__setitem__(0, 5))                       # awal bukan im_start
    n0 = sum(b["attention_mask"][0])
    bad(lambda x, y, a: y[0].__setitem__(n0 - 1, 5))                  # akhir bukan im_end


# ------------------------------------------------------------------ data
def write(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return p


def test_load_pairs_ok_dan_menyebut_berkas_baris_saat_salah(tmp_path):
    ok = write(tmp_path, "a.jsonl", [{"prompt": render_prompt("Q1"), "response": "R1", "kind": "contrast"}])
    prs = tq.load_pairs([ok])
    assert prs[0]["instruction"] == "Q1" and prs[0]["kind"] == "contrast"
    for bad_row in ({"prompt": "Q", "response": "R"}, {"prompt": render_prompt("Q"), "response": " "},
                    {"prompt": render_prompt("Q")}, ["x"]):
        p = write(tmp_path, "b.jsonl", [bad_row])
        with pytest.raises(ValueError, match=r"b\.jsonl:1"):
            tq.load_pairs([p])
    empty = tmp_path / "e.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tidak ada pasangan"):
        tq.load_pairs([empty])


# ------------------------------------------------------------------ SFTConfig
def test_select_config_kwargs_wajib_hilang_error_opsional_dibuang():
    kw, dropped = tq.select_config_kwargs({"output_dir", "a"}, {"output_dir": "o"}, {"a": 1, "b": 2})
    assert kw == {"output_dir": "o", "a": 1} and dropped == ["b"]
    with pytest.raises(ValueError, match="wajib"):
        tq.select_config_kwargs({"a"}, {"output_dir": "o"}, {})


# ------------------------------------------------------------------ CLI
def test_main_menolak_tanpa_gate_sebelum_menyentuh_data_atau_tokenizer(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("tidak boleh dipanggil")
    monkeypatch.setattr(tq, "load_tokenizer", boom)
    monkeypatch.setattr(tq, "load_pairs", boom)
    monkeypatch.setattr(tq, "run_training", boom)
    rc = tq.main(["--train", str(tmp_path / "x.jsonl"), "--output-dir", str(tmp_path / "o")])
    assert rc == tq.EXIT_REFUSED
    assert "Training rule" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_main_dry_run_tidak_memanggil_training_dan_mencetak_manifest(tmp_path, monkeypatch, capsys):
    f = write(tmp_path, "t.jsonl", [{"prompt": render_prompt(f"ins{i}"), "response": f"jawab {i}",
                                     "kind": "contrast"} for i in range(60)] * 2)
    monkeypatch.setattr(tq, "load_tokenizer", lambda m, r: FakeTok())

    def boom(*a, **k):
        raise AssertionError("training tidak boleh jalan pada dry-run")
    monkeypatch.setattr(tq, "run_training", boom)
    rc = tq.main(["--train", str(f), "--output-dir", str(tmp_path / "o"), "--dry-run", "--val-frac", "0.1"])
    assert rc == 0
    m = json.loads(capsys.readouterr().out)
    assert m["pairs_total"] == 120 and m["unique_instructions"] == 60
    assert m["train_rows"] + m["val_rows"] == 120 and m["val_rows"] > 0
    assert m["pairs_by_kind"] == {"contrast": 120} and m["dry_run"] is True
    assert m["revision"] == tq.DEFAULT_REVISION and len(m["data_files"][str(f)]) == 64
    assert m["boundary_token_mismatches"] == 0 and m["response_tokens_supervised"] > 0
    assert not (tmp_path / "o").exists()


def test_main_dry_run_data_buruk_exit_3(tmp_path, monkeypatch, capsys):
    f = write(tmp_path, "t.jsonl", [{"prompt": "bukan format", "response": "r"}])
    monkeypatch.setattr(tq, "load_tokenizer", lambda m, r: FakeTok())
    assert tq.main(["--train", str(f), "--output-dir", str(tmp_path / "o"), "--dry-run"]) == tq.EXIT_DATA
    assert "DATA/TOKENIZER GAGAL" in capsys.readouterr().err


def test_main_dengan_gate_memanggil_run_training_dan_menulis_manifest(tmp_path, monkeypatch, capsys):
    f = write(tmp_path, "t.jsonl", [{"prompt": render_prompt(f"i{i}"), "response": "r"} for i in range(30)])
    monkeypatch.setattr(tq, "load_tokenizer", lambda m, r: FakeTok())
    seen = {}

    def fake_run(args, tok, ids, tr, va, manifest):
        seen["rows"] = (len(tr), len(va))
        manifest["marker"] = 1
    monkeypatch.setattr(tq, "run_training", fake_run)
    out = tmp_path / "o"
    assert tq.main(["--train", str(f), "--output-dir", str(out), "--confirm-phase1-gate-cleared"]) == 0
    assert seen["rows"][0] > 0
    man = json.loads((out / "train_manifest.json").read_text(encoding="utf-8"))
    assert man["marker"] == 1 and man["dry_run"] is False and "library_versions" in man


# ------------------------------------------------------------------ statis
def test_statis_tanpa_trust_remote_code_true_dan_tanpa_hapus_berkas():
    src = Path(tq.__file__).read_text(encoding="utf-8")
    assert "trust_remote_code=True" not in src
    assert "trust_remote_code=False" in src
    assert "load_in_4bit=True" in src and "bnb_4bit_quant_type=\"nf4\"" in src
    assert "bnb_4bit_compute_dtype=torch.float16" in src and "\"bf16\": False" in src
    assert not re.search(r"\b(rmtree|os\.remove|unlink|os\.system)\b", src)


def test_default_revision_sama_dengan_pin_di_experiments():
    exp = (Path(__file__).resolve().parents[1] / "docs" / "EXPERIMENTS.md").read_text(encoding="utf-8")
    assert f"| Qwen/Qwen3-8B-Base | {tq.DEFAULT_REVISION} |" in exp


# ------------------------------------------------------------------ tambahan hasil uji mutasi
def test_recover_instruction_prefix_dan_suffix_diperiksa_terpisah():
    with pytest.raises(ValueError):
        tq.recover_instruction("SALAH:\n" + "a" * 40 + "\n### Assistant:\n")
    with pytest.raises(ValueError):
        tq.recover_instruction("### User:\n" + "a" * 40)


def test_encode_pair_menolak_bila_respons_tidak_berakhir_im_end():
    class Strip(FakeTok):
        def __call__(self, text, add_special_tokens=False):
            ids = super().__call__(text, add_special_tokens)["input_ids"]
            return {"input_ids": ids[:-1] if text.endswith(tq.IM_END) and not text.endswith("assistant\n") else ids}
    with pytest.raises(ValueError, match="im_end"):
        tq.encode_pair(Strip(), pair("Q", "ab"), ids_of(), 1000)


def test_check_rows_masking_kasus_terisolasi():
    tok, ids = FakeTok(), ids_of()
    good = tq.encode_pair(tok, pair("Q", "abcd"), ids, 1000)
    x, y = good["input_ids"], good["labels"]
    iso = {
        "ekor tak disupervisi": ({"input_ids": x + [5], "labels": y}, "panjang"),
        "lubang di tengah": ({"input_ids": x, "labels": y[:-3] + [-100] + y[-2:]}, "kontigu"),
        "akhir bukan im_end": ({"input_ids": x[:-1] + [5], "labels": y[:-1] + [5]}, "im_end"),
    }
    for name, (row, frag) in iso.items():
        with pytest.raises(ValueError, match=frag):
            tq.check_rows_masking([row], ids)


def test_pad_batch_kosong_pesan_eksplisit():
    with pytest.raises(ValueError, match="batch kosong"):
        tq.pad_batch([], 0)


def test_collate_memakai_pad_id_dan_menghasilkan_tiga_kunci():
    b = tq.ResponseOnlyCollator(7).collate([{"input_ids": [1, 2], "labels": [-100, 2]},
                                            {"input_ids": [3], "labels": [3]}])
    assert set(b) == {"input_ids", "labels", "attention_mask"}
    assert b["input_ids"] == [[1, 2], [3, 7]]


def test_call_mengonversi_semua_kunci_ke_tensor_long(monkeypatch):
    class FakeTorch:
        long = "LONG"

        @staticmethod
        def tensor(v, dtype=None):
            return (v, dtype)
    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    out = tq.ResponseOnlyCollator(7)([{"input_ids": [1, 2], "labels": [-100, 2]},
                                      {"input_ids": [3], "labels": [3]}])
    assert set(out) == {"input_ids", "labels", "attention_mask"}
    assert out["input_ids"] == ([[1, 2], [3, 7]], "LONG")
    assert out["attention_mask"] == ([[1, 1], [1, 0]], "LONG")


def test_split_instruksi_sama_respons_beda_tetap_satu_sisi():
    ps = [pair(f"ins{i}", f"resp{j}") for i in range(300) for j in range(3)]
    tr, va = tq.split_by_instruction(ps, 0.2, seed=5)
    assert va and {p["instruction"] for p in tr}.isdisjoint({p["instruction"] for p in va})


def test_special_tokens_menolak_token_yang_dipetakan_ke_unk():
    class Unk(FakeTok):
        def __call__(self, text, add_special_tokens=False):
            if text == tq.IM_END:
                return {"input_ids": [0]}
            return super().__call__(text, add_special_tokens)

        def convert_tokens_to_ids(self, tok):
            return 0 if tok == tq.IM_END else super().convert_tokens_to_ids(tok)
    with pytest.raises(ValueError, match="vocab"):
        tq.check_special_tokens(Unk())


def test_check_batch_masking_kasus_terisolasi():
    tok, ids = FakeTok(), ids_of()
    rows = [tq.encode_pair(tok, pair("Q", "abcd"), ids, 1000)]
    b = tq.pad_batch(rows, ids["pad"])
    n = sum(b["attention_mask"][0])

    def bad(fn, frag):
        x = [list(r) for r in b["input_ids"]]
        y = [list(r) for r in b["labels"]]
        fn(x, y)
        with pytest.raises(ValueError, match=frag):
            tq.check_batch_masking(x, y, b["attention_mask"], ids)
    bad(lambda x, y: y[0].__setitem__(n - 2, 5), "label respons")
    bad(lambda x, y: y[0].__setitem__(n - 1, -100), "terakhir")
    bad(lambda x, y: y.__setitem__(0, [-100] * len(y[0])), "tidak ada token tersupervisi")


def _bad_rows():
    return [{"input_ids": [9001, 1], "labels": [9001, 1]}], 0


def test_main_menjalankan_pemeriksaan_masking_untuk_latih_dan_validasi(tmp_path, monkeypatch, capsys):
    f = write(tmp_path, "t.jsonl", [{"prompt": render_prompt(f"i{i}"), "response": "r"} for i in range(60)])
    monkeypatch.setattr(tq, "load_tokenizer", lambda m, r: FakeTok())
    good = tq.build_rows
    monkeypatch.setattr(tq, "build_rows", lambda *a, **k: _bad_rows())
    args = ["--train", str(f), "--output-dir", str(tmp_path / "o"), "--dry-run", "--val-frac", "0.3"]
    assert tq.main(args) == tq.EXIT_DATA
    calls = {"n": 0}

    def second_bad(*a, **k):
        calls["n"] += 1
        return good(*a, **k) if calls["n"] == 1 else _bad_rows()
    monkeypatch.setattr(tq, "build_rows", second_bad)
    assert tq.main(args) == tq.EXIT_DATA
    assert calls["n"] == 2


def test_main_himpunan_latih_kosong_pesan_eksplisit(tmp_path, monkeypatch, capsys):
    f = write(tmp_path, "t.jsonl", [{"prompt": render_prompt(f"i{i}"), "response": "r"} for i in range(5)])
    monkeypatch.setattr(tq, "load_tokenizer", lambda m, r: FakeTok())
    rc = tq.main(["--train", str(f), "--output-dir", str(tmp_path / "o"), "--dry-run", "--val-frac", "0.9999999"])
    assert rc == tq.EXIT_DATA and "himpunan latih kosong" in capsys.readouterr().err


def test_main_manifest_sha_dan_dropped_total(tmp_path, monkeypatch, capsys):
    rows = [{"prompt": render_prompt(f"i{i}"), "response": ("x" * 400 if i % 2 else "r")} for i in range(80)]
    f = write(tmp_path, "t.jsonl", rows)
    monkeypatch.setattr(tq, "load_tokenizer", lambda m, r: FakeTok())
    rc = tq.main(["--train", str(f), "--output-dir", str(tmp_path / "o"), "--dry-run", "--val-frac", "0.5",
                  "--max-len", "100", "--drop-too-long"])
    assert rc == 0
    m = json.loads(capsys.readouterr().out)
    assert m["data_files"][str(f)] == tq.sha256_file(f) != "0" * 64
    assert m["dropped_too_long"] == 40 and m["train_rows"] + m["val_rows"] == 40 and m["val_rows"] > 0


# ================================================================== mode --smoke (DECISIONS D11)
# Pustaka berat diganti objek palsu: yang diuji adalah ALUR KONTROL skrip (apa yang dipanggil dan apa
# yang tidak), bukan perilaku pustaka asli. Asumsi tentang API pustaka asli tetap belum terverifikasi.
import dataclasses  # noqa: E402
import types  # noqa: E402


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
        self.input_grads = False

    def enable_input_require_grads(self):
        self.input_grads = True

    def named_parameters(self):
        return list(self._params)

    def parameters(self):
        return [p for _, p in self._params]


@dataclasses.dataclass
class FakeSFTConfig:  # sengaja TANPA dataset_kwargs dan eos_token: harus dibuang dan dicatat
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


class FakeDataset:
    def __init__(self, rows):
        self.rows = rows
        self.column_names = list(rows[0]) if rows else []

    @classmethod
    def from_list(cls, rows):
        return cls(rows)


def install_fakes(monkeypatch, calls, lora_dtype="float32", cuda=True, with_trainable=True,
                  drop_label_col=False, bad_batch=False, config_cls=FakeSFTConfig, n_gpu=1):
    torch = types.ModuleType("torch")
    torch.float16, torch.float32, torch.long = "float16", "float32", "long"
    torch.cuda = types.SimpleNamespace(is_available=lambda: cuda, device_count=lambda: n_gpu,
                                       max_memory_allocated=lambda: 3 * 2 ** 30)
    torch.tensor = lambda v, dtype=None: FakeTensor(v)

    tr = types.ModuleType("transformers")
    tr.__version__ = "5.20.2"
    tr.Qwen3ForCausalLM = object
    tr.set_seed = lambda s: calls.setdefault("seed", s)
    tr.BitsAndBytesConfig = lambda **kw: calls.setdefault("bnb", kw)

    class AutoModel:
        @staticmethod
        def from_pretrained(name, **kw):
            calls["from_pretrained"] = (name, kw)
            return FakeModel([("base.w", FakeParam("float16", requires_grad=False, n=1000))])
    tr.AutoModelForCausalLM = AutoModel

    ds = types.ModuleType("datasets")
    ds.Dataset = FakeDataset

    pf = types.ModuleType("peft")
    pf.LoraConfig = lambda **kw: calls.setdefault("lora", kw)

    def get_peft_model(model, cfg):
        calls["input_grads"], calls["use_cache"] = model.input_grads, model.config.use_cache
        extra = [("lora.A", FakeParam(lora_dtype, True, 5))] if with_trainable else []
        return FakeModel(model.named_parameters() + extra)
    pf.get_peft_model = get_peft_model

    class FakeTrainer:
        def __init__(self, model, args, train_dataset, eval_dataset, data_collator, processing_class):
            calls["trainer_args"] = args
            calls["eval_rows"] = None if eval_dataset is None else len(eval_dataset.rows)
            self.collator = data_collator
            rows = train_dataset.rows
            if drop_label_col:
                rows = [{"input_ids": r["input_ids"]} for r in rows]
            self.train_dataset = FakeDataset(rows)
            self.rows = train_dataset.rows
            self.state = types.SimpleNamespace(log_history=[{"loss": 1.0}])

        def get_train_dataloader(self):
            batch = self.collator(self.rows[:2])
            if bad_batch:
                batch["labels"] = FakeTensor([list(r) for r in batch["input_ids"].tolist()])
            return [batch]

        def train(self):
            calls["train"] = calls.get("train", 0) + 1
            return types.SimpleNamespace(metrics={"train_loss": 1.5})

        def save_model(self, path):
            calls["save_model"] = path
    trl = types.ModuleType("trl")
    trl.SFTConfig, trl.SFTTrainer = config_cls, FakeTrainer
    for name, mod in (("torch", torch), ("transformers", tr), ("datasets", ds), ("peft", pf), ("trl", trl)):
        monkeypatch.setitem(sys.modules, name, mod)


class FakeSaveTok(FakeTok):
    saved = []

    def save_pretrained(self, path):
        FakeSaveTok.saved.append(path)


def fake_run(monkeypatch, tmp_path, extra, **opts):
    calls = {}
    install_fakes(monkeypatch, calls, **opts)
    tok, ids = FakeSaveTok(), ids_of()
    pairs = [pair(f"ins{i}", f"resp{i}") for i in range(40)]
    train_rows, _ = tq.build_rows(tok, pairs[:30], ids, 1000)
    val_rows, _ = tq.build_rows(tok, pairs[30:], ids, 1000)
    args = tq.build_parser().parse_args(["--train", "x.jsonl", "--output-dir", str(tmp_path / "o")] + extra)
    manifest = {}
    tq.run_training(args, tok, ids, train_rows, val_rows, manifest)
    return manifest, calls


SMOKE = ["--smoke", "--confirm-smoke-only-no-training"]


def test_smoke_tidak_memanggil_train_atau_menyimpan_adapter_dan_mencatat_hasil(monkeypatch, tmp_path):
    m, calls = fake_run(monkeypatch, tmp_path, SMOKE)
    assert "train" not in calls and "save_model" not in calls
    assert m["smoke"] == {"trainer_constructed": True, "train_called": False, "optimizer_steps": 0}
    assert m["batch_masking_check"] == "passed" and m["cuda_max_memory_allocated_gib"] == 3.0
    assert "train_metrics" not in m and m["trainable_params"] == 5
    assert sorted(m["sft_config_dropped_fields"]) == ["dataset_kwargs", "eos_token"]
    assert calls["eval_rows"] == 10 and calls["trainer_args"].eval_strategy == "epoch"
    assert calls["seed"] == 42 and calls["input_grads"] is True and calls["use_cache"] is False


def test_smoke_memuat_model_ter_pin_4bit_nf4_fp16_dan_lora_semua_proyeksi(monkeypatch, tmp_path):
    _, calls = fake_run(monkeypatch, tmp_path, SMOKE)
    name, kw = calls["from_pretrained"]
    assert name == tq.DEFAULT_MODEL and kw["revision"] == tq.DEFAULT_REVISION
    assert kw["device_map"] == {"": 0} and kw["trust_remote_code"] is False
    assert kw["dtype"] == "float16" and "torch_dtype" not in kw and kw["attn_implementation"] == "sdpa"
    assert calls["bnb"]["bnb_4bit_quant_type"] == "nf4" and calls["bnb"]["bnb_4bit_compute_dtype"] == "float16"
    assert calls["bnb"]["load_in_4bit"] is True and calls["bnb"]["bnb_4bit_use_double_quant"] is True
    lo = calls["lora"]
    assert lo["target_modules"] == list(tq.LORA_TARGETS) and lo["r"] == 16 and lo["lora_alpha"] == 32
    assert lo["lora_dropout"] == 0.05 and lo["bias"] == "none" and lo["task_type"] == "CAUSAL_LM"
    cfg = calls["trainer_args"]
    assert cfg.gradient_checkpointing is True and cfg.gradient_checkpointing_kwargs == {"use_reentrant": False}
    assert cfg.packing is False and cfg.remove_unused_columns is False and cfg.output_dir == str(tmp_path / "o")
    assert cfg.per_device_train_batch_size == 1 and cfg.gradient_accumulation_steps == 16
    assert cfg.fp16 is True and cfg.bf16 is False and cfg.optim == "paged_adamw_8bit"
    assert cfg.max_length == 1024 and cfg.warmup_steps >= 1


def test_transformers_4_memakai_torch_dtype(monkeypatch, tmp_path):
    calls = {}
    install_fakes(monkeypatch, calls)
    sys.modules["transformers"].__version__ = "4.57.1"
    tok, ids = FakeSaveTok(), ids_of()
    rows, _ = tq.build_rows(tok, [pair("a", "b")] * 3, ids, 1000)
    args = tq.build_parser().parse_args(["--train", "x", "--output-dir", str(tmp_path / "o")] + SMOKE)
    tq.run_training(args, tok, ids, rows, [], {})
    kw = calls["from_pretrained"][1]
    assert kw["torch_dtype"] == "float16" and "dtype" not in kw
    assert calls["eval_rows"] is None and calls["trainer_args"].eval_strategy == "no"


def test_mode_latih_memanggil_train_sekali_dan_menyimpan_adapter(monkeypatch, tmp_path):
    m, calls = fake_run(monkeypatch, tmp_path, ["--confirm-phase1-gate-cleared"])
    assert calls["train"] == 1 and calls["save_model"] == str(tmp_path / "o")
    assert m["train_metrics"] == {"train_loss": 1.5} and "smoke" not in m
    assert m["log_history_tail"] == [{"loss": 1.0}] and FakeSaveTok.saved[-1] == str(tmp_path / "o")
    assert m["steps_per_epoch"] == 2 and m["total_steps"] == 6 and m["warmup_steps"] == 1


def test_run_training_berhenti_bila_cuda_tidak_ada(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="CUDA"):
        fake_run(monkeypatch, tmp_path, SMOKE, cuda=False)


def test_run_training_menolak_lora_bukan_fp32(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="fp32"):
        fake_run(monkeypatch, tmp_path, SMOKE, lora_dtype="float16")


def test_run_training_menolak_tanpa_parameter_terlatih(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="parameter terlatih"):
        fake_run(monkeypatch, tmp_path, SMOKE, with_trainable=False)


def test_run_training_menolak_sftconfig_tanpa_field_wajib(monkeypatch, tmp_path):
    @dataclasses.dataclass
    class NoFp16:
        output_dir: str = ""
        learning_rate: float = 0.0
    with pytest.raises(SystemExit, match="fp16"):
        fake_run(monkeypatch, tmp_path, SMOKE, config_cls=NoFp16)


def test_run_training_menolak_dataset_yang_kehilangan_kolom_label(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="labels"):
        fake_run(monkeypatch, tmp_path, SMOKE, drop_label_col=True)


def test_run_training_menolak_batch_nyata_yang_masking_salah_sebelum_train(monkeypatch, tmp_path):
    calls = {}
    with pytest.raises(ValueError, match="batch"):
        fake_run(monkeypatch, tmp_path, ["--confirm-phase1-gate-cleared"], bad_batch=True)


# ------------------------------------------------------------------ gerbang CLI untuk --smoke
def _no_heavy(monkeypatch):
    monkeypatch.setattr(tq, "load_tokenizer", lambda m, r: FakeTok())
    seen = {}

    def fake_run_training(args, tok, ids, tr, va, manifest):
        seen["args"] = args
        manifest["marker"] = 1
    monkeypatch.setattr(tq, "run_training", fake_run_training)
    return seen


def _data(tmp_path):
    return write(tmp_path, "t.jsonl", [{"prompt": render_prompt(f"i{i}"), "response": "r"} for i in range(30)])


def test_smoke_ditolak_tanpa_flag_smoke_walau_flag_gerbang_ada(tmp_path, monkeypatch, capsys):
    seen = _no_heavy(monkeypatch)
    out = str(tmp_path / "o")
    for extra in (["--smoke"], ["--smoke", "--confirm-phase1-gate-cleared"]):
        assert tq.main(["--train", str(_data(tmp_path)), "--output-dir", out] + extra) == tq.EXIT_REFUSED
    assert "D11" in capsys.readouterr().err and "args" not in seen and not (tmp_path / "o").exists()


def test_smoke_dan_dry_run_bersamaan_ditolak(tmp_path, monkeypatch):
    seen = _no_heavy(monkeypatch)
    rc = tq.main(["--train", str(_data(tmp_path)), "--output-dir", str(tmp_path / "o"), "--dry-run"] + SMOKE)
    assert rc == tq.EXIT_REFUSED and "args" not in seen


def test_smoke_dengan_flag_menulis_smoke_manifest_bukan_train_manifest(tmp_path, monkeypatch):
    seen = _no_heavy(monkeypatch)
    out = tmp_path / "o"
    assert tq.main(["--train", str(_data(tmp_path)), "--output-dir", str(out)] + SMOKE) == 0
    assert seen["args"].smoke is True
    assert (out / "smoke_manifest.json").exists() and not (out / "train_manifest.json").exists()
    man = json.loads((out / "smoke_manifest.json").read_text(encoding="utf-8"))
    assert man["mode"] == "smoke" and man["marker"] == 1 and "library_versions" in man


def test_mode_manifest_latih_dan_dry_run(tmp_path, monkeypatch, capsys):
    _no_heavy(monkeypatch)
    out = tmp_path / "o"
    assert tq.main(["--train", str(_data(tmp_path)), "--output-dir", str(out), "--confirm-phase1-gate-cleared"]) == 0
    assert json.loads((out / "train_manifest.json").read_text(encoding="utf-8"))["mode"] == "train"
    capsys.readouterr()
    assert tq.main(["--train", str(_data(tmp_path)), "--output-dir", str(tmp_path / "o2"), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "dry_run"


# ------------------------------------------------------------------ perbaikan setelah smoke pertama (2026-12-04)
@pytest.mark.parametrize("n", [0, 2])
def test_run_training_menolak_selain_satu_gpu_sebelum_memuat_model(monkeypatch, tmp_path, n):
    calls = {}
    with pytest.raises(SystemExit, match="CUDA_VISIBLE_DEVICES=0"):
        fake_run_with_calls(monkeypatch, tmp_path, calls, n_gpu=n)
    assert "from_pretrained" not in calls


def fake_run_with_calls(monkeypatch, tmp_path, calls, **opts):
    install_fakes(monkeypatch, calls, **opts)
    tok, ids = FakeSaveTok(), ids_of()
    rows, _ = tq.build_rows(tok, [pair("a", "b")] * 3, ids, 1000)
    args = tq.build_parser().parse_args(["--train", "x", "--output-dir", str(tmp_path / "o")] + SMOKE)
    return tq.run_training(args, tok, ids, rows, [], {})


def _clean_env(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "tmp")   # mencatat keadaan awal agar dipulihkan
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")


def test_main_mengatur_satu_gpu_bila_belum_diatur_dan_memangkas_daftar(tmp_path, monkeypatch):
    import os
    _no_heavy(monkeypatch)
    _clean_env(monkeypatch)
    assert tq.main(["--train", str(_data(tmp_path)), "--output-dir", str(tmp_path / "o1")] + SMOKE) == 0
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert tq.main(["--train", str(_data(tmp_path)), "--output-dir", str(tmp_path / "o2")] + SMOKE) == 0
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    assert tq.main(["--train", str(_data(tmp_path)), "--output-dir", str(tmp_path / "o3")] + SMOKE) == 0
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


@pytest.mark.parametrize("before,after", [
    (None, "0"), ("0,1", "0"), ("1", "1"), ("1,0", "1"), (" 2 , 3", "2"),
    ("GPU-aaa,GPU-bbb", "GPU-aaa"), ("", ""), (",1", ",1"), ("-1", "-1"),
])
def test_limit_to_one_gpu_kasus(before, after):
    env = {} if before is None else {"CUDA_VISIBLE_DEVICES": before}
    assert tq.limit_to_one_gpu(env) == after and env["CUDA_VISIBLE_DEVICES"] == after


def test_batas_gpu_dipasang_sebelum_tokenizer_dan_pustaka_dimuat(tmp_path, monkeypatch):
    import os
    seen = {}

    def tok(m, r):
        seen["tokenizer"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        return FakeTok()

    def versions():
        seen["versions"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        return {}
    monkeypatch.setattr(tq, "load_tokenizer", tok)
    monkeypatch.setattr(tq, "library_versions", versions)
    monkeypatch.setattr(tq, "run_training", lambda *a, **k: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    assert tq.main(["--train", str(_data(tmp_path)), "--output-dir", str(tmp_path / "o")] + SMOKE) == 0
    assert seen == {"tokenizer": "0", "versions": "0"}


def test_dry_run_tidak_mengubah_cuda_visible_devices(tmp_path, monkeypatch):
    import os
    _no_heavy(monkeypatch)
    _clean_env(monkeypatch)
    assert tq.main(["--train", str(_data(tmp_path)), "--output-dir", str(tmp_path / "o"), "--dry-run"]) == 0
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_main_mencatat_error_di_manifest_dan_meneruskan_pengecualian(tmp_path, monkeypatch):
    monkeypatch.setattr(tq, "load_tokenizer", lambda m, r: FakeTok())

    def boom(*a, **k):
        raise RuntimeError("kegagalan buatan")
    monkeypatch.setattr(tq, "run_training", boom)
    _clean_env(monkeypatch)
    out = tmp_path / "o"
    with pytest.raises(RuntimeError, match="buatan"):
        tq.main(["--train", str(_data(tmp_path)), "--output-dir", str(out)] + SMOKE)
    man = json.loads((out / "smoke_manifest.json").read_text(encoding="utf-8"))
    assert man["error"] == "RuntimeError: kegagalan buatan" and man["mode"] == "smoke"


def test_main_berkas_data_tidak_ada_exit_3_tanpa_traceback(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tq, "load_tokenizer", lambda m, r: FakeTok())
    rc = tq.main(["--train", str(tmp_path / "tidak_ada.jsonl"), "--output-dir", str(tmp_path / "o"), "--dry-run"])
    err = capsys.readouterr().err
    assert rc == tq.EXIT_DATA and "FileNotFoundError" in err and "tidak_ada.jsonl" in err


# ------------------------------------------------------------------ DA-10: celah dari uji mutasi (2026-12-12)
# Menutup mutan yang selamat pada run pemilik (197 mati, 30 selamat dari 227). Tingkat: unit, tanpa GPU dan tanpa torch asli.
@dataclasses.dataclass
class FullSFTConfig(FakeSFTConfig):  # punya SEMUA field opsional: tidak ada yang dibuang
    dataset_kwargs: dict = None
    eos_token: str = None


def test_exit_code_values_are_pinned_and_distinct():
    assert (tq.EXIT_REFUSED, tq.EXIT_DATA) == (2, 3)


def _fake_transformers_tokenizer(monkeypatch, pad):
    calls = {}
    tok = types.SimpleNamespace(pad_token=pad, eos_token="semula")

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(name, **kw):
            calls["args"] = (name, kw)
            return tok
    mod = types.ModuleType("transformers")
    mod.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", mod)
    return tok, calls


def test_load_tokenizer_pad_bila_kosong_eos_im_end_pin_revisi_tanpa_trust_remote_code(monkeypatch):
    tok, calls = _fake_transformers_tokenizer(monkeypatch, None)
    assert tq.load_tokenizer("m", "rev") is tok
    assert tok.pad_token == tq.ENDOFTEXT and tok.eos_token == tq.IM_END
    assert calls["args"] == ("m", {"revision": "rev", "trust_remote_code": False})


def test_load_tokenizer_tidak_menimpa_pad_yang_sudah_ada(monkeypatch):
    tok, _ = _fake_transformers_tokenizer(monkeypatch, "<pad>")
    tq.load_tokenizer("m", "rev")
    assert tok.pad_token == "<pad>" and tok.eos_token == tq.IM_END


def test_field_opsional_yang_dibuang_dicetak_sebagai_peringatan_dan_tidak_bila_tidak_ada(monkeypatch, tmp_path, capsys):
    m, _ = fake_run(monkeypatch, tmp_path, SMOKE)
    out = capsys.readouterr().out
    assert "PERINGATAN" in out and "dataset_kwargs" in out and "eos_token" in out
    m, calls = fake_run(monkeypatch, tmp_path, SMOKE, config_cls=FullSFTConfig)
    out = capsys.readouterr().out
    assert "PERINGATAN" not in out and m["sft_config_dropped_fields"] == []
    cfg = calls["trainer_args"]
    assert cfg.dataset_kwargs == {"skip_prepare_dataset": True} and cfg.eos_token == tq.IM_END


def test_nilai_konfigurasi_training_saat_ini_dipin(monkeypatch, tmp_path):
    # Pin USULAN saat ini (docstring: hiperparameter default belum ada instruksi tertulis pemilik);
    # mengubahnya dengan sengaja berarti mengubah tes ini bersama keputusan.
    _, calls = fake_run(monkeypatch, tmp_path, SMOKE, config_cls=FullSFTConfig)
    cfg = calls["trainer_args"]
    assert (cfg.logging_steps, cfg.save_strategy, cfg.save_total_limit, cfg.report_to) == (5, "epoch", 2, "none")
    assert (cfg.lr_scheduler_type, cfg.weight_decay, cfg.max_grad_norm) == ("cosine", 0.0, 1.0)
    assert (cfg.seed, cfg.data_seed, cfg.per_device_eval_batch_size) == (42, 42, 1)


def test_memori_cuda_dibulatkan_dua_desimal_dan_log_history_lima_terakhir(monkeypatch, tmp_path):
    calls = {}
    install_fakes(monkeypatch, calls)
    sys.modules["torch"].cuda.max_memory_allocated = lambda: int(3.14159 * 2 ** 30)
    trainer_cls = sys.modules["trl"].SFTTrainer
    orig_train = trainer_cls.train

    def train(self):
        self.state.log_history = [{"loss": i} for i in range(8)]
        return orig_train(self)
    monkeypatch.setattr(trainer_cls, "train", train)
    tok, ids = FakeSaveTok(), ids_of()
    rows, _ = tq.build_rows(tok, [pair("a", "b")] * 3, ids, 1000)
    args = tq.build_parser().parse_args(["--train", "x", "--output-dir", str(tmp_path / "o"),
                                         "--confirm-phase1-gate-cleared"])
    manifest = {}
    tq.run_training(args, tok, ids, rows, [], manifest)
    assert manifest["cuda_max_memory_allocated_gib"] == 3.14
    assert manifest["log_history_tail"] == [{"loss": i} for i in range(3, 8)]


def test_git_head_memakai_rev_parse_head_dan_toleran_terhadap_kegagalan(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        return types.SimpleNamespace(stdout=" abc123\n")
    monkeypatch.setattr(tq.subprocess, "run", fake_run)
    assert tq._git_head() == "abc123"
    assert seen["cmd"] == ["git", "rev-parse", "HEAD"]
    assert seen["kw"]["capture_output"] is True and seen["kw"]["text"] is True
    assert seen["kw"]["cwd"] == Path(tq.__file__).resolve().parent and "timeout" in seen["kw"]
    monkeypatch.setattr(tq.subprocess, "run", lambda cmd, **kw: types.SimpleNamespace(stdout="\n"))
    assert tq._git_head() is None

    def boom(cmd, **kw):
        raise OSError("tidak ada git")
    monkeypatch.setattr(tq.subprocess, "run", boom)
    assert tq._git_head() is None


def test_library_versions_mencatat_versi_ketiadaan_dan_versi_python(monkeypatch):
    def fake_import(name, *a, **k):
        if name == "peft":
            raise ImportError("tidak ada")
        if name == "accelerate":
            return types.SimpleNamespace()
        return types.SimpleNamespace(__version__="9.9")
    monkeypatch.setattr(tq, "__import__", fake_import, raising=False)
    out = tq.library_versions()
    assert set(out) == {"python", "torch", "transformers", "trl", "peft", "bitsandbytes", "accelerate", "datasets"}
    assert re.fullmatch(r"\d+\.\d+\.\d+\S*", out["python"])
    assert out["torch"] == "9.9" and out["accelerate"] == "?"
    assert out["peft"].startswith("TIDAK TERPASANG (ImportError")


def test_dry_run_tanpa_validasi_mencatat_nol_dibuang_dan_nol_baris_validasi(tmp_path, monkeypatch, capsys):
    f = write(tmp_path, "t.jsonl", [{"prompt": render_prompt(f"i{i}"), "response": "r"} for i in range(30)])
    monkeypatch.setattr(tq, "load_tokenizer", lambda m, r: FakeTok())
    assert tq.main(["--train", str(f), "--output-dir", str(tmp_path / "o"), "--dry-run", "--val-frac", "0"]) == 0
    m = json.loads(capsys.readouterr().out)
    assert m["val_rows"] == 0 and m["train_rows"] == 30 and m["dropped_too_long"] == 0


def test_jumlah_token_manifest_persis(tmp_path, monkeypatch, capsys):
    f = write(tmp_path, "t.jsonl", [{"prompt": render_prompt(f"i{i:02d}"), "response": "ab"} for i in range(40)])
    monkeypatch.setattr(tq, "load_tokenizer", lambda m, r: FakeTok())
    assert tq.main(["--train", str(f), "--output-dir", str(tmp_path / "o"), "--dry-run", "--val-frac", "0.25"]) == 0
    m = json.loads(capsys.readouterr().out)
    n_prompt = len(FakeTok()(tq.render_chatml_prompt("i00"))["input_ids"])
    assert m["train_rows"] > 0
    assert m["response_tokens_supervised"] == 3 * m["train_rows"]            # a, b, <|im_end|>
    assert m["tokens_total"] == (n_prompt + 3) * m["train_rows"]


def test_parser_mewajibkan_train_dan_output_dir_dan_deskripsi_dari_baris_pertama_docstring(capsys):
    for argv in (["--output-dir", "o"], ["--train", "x"]):
        with pytest.raises(SystemExit) as e:
            tq.build_parser().parse_args(argv)
        assert e.value.code == 2
    capsys.readouterr()
    assert tq.build_parser().description.startswith("SFT QLoRA untuk Qwen3-8B-Base")


def test_direktori_keluaran_bersarang_dan_yang_sudah_ada_diterima(tmp_path, monkeypatch):
    _no_heavy(monkeypatch)
    _clean_env(monkeypatch)
    nested = tmp_path / "a" / "b" / "c"
    assert tq.main(["--train", str(_data(tmp_path)), "--output-dir", str(nested)] + SMOKE) == 0
    assert (nested / "smoke_manifest.json").exists()
    existing = tmp_path / "ada"
    existing.mkdir()
    assert tq.main(["--train", str(_data(tmp_path)), "--output-dir", str(existing)] + SMOKE) == 0
    assert (existing / "smoke_manifest.json").exists()


def test_manifest_tercetak_dan_tertulis_dengan_indent_dua_dan_non_ascii_literal(tmp_path, monkeypatch, capsys):
    rows = [{"prompt": render_prompt(f"i{i}"), "response": "r", "kind": "ké"} for i in range(30)]
    f = write(tmp_path, "t.jsonl", rows)
    _no_heavy(monkeypatch)
    _clean_env(monkeypatch)
    out_dir = tmp_path / "o"
    assert tq.main(["--train", str(f), "--output-dir", str(out_dir)] + SMOKE) == 0
    printed = capsys.readouterr().out
    written = (out_dir / "smoke_manifest.json").read_text(encoding="utf-8")
    for text in (printed, written):
        assert text.startswith('{\n  "') and "ké" in text and "\\u00e9" not in text
