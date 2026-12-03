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
