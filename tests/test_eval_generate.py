"""Tes eval_hf_generate: pure-Python (tanpa torch) + validasi berkas prompt proyek."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_hf_generate as g  # noqa: E402

PROMPTS = ROOT / "evals" / "gen_id_prompts_v0.jsonl"


def test_text_metrics_indonesian_vs_english():
    idm = g.text_metrics("Firewall adalah sistem yang dapat memblokir lalu lintas dari luar dan untuk melindungi jaringan")
    enm = g.text_metrics("The firewall is a system that can block traffic from outside and to protect the network")
    assert idm["id_stopword_share"] > 0.7 and enm["id_stopword_share"] < 0.3
    assert idm["cjk_ratio"] == 0.0


def test_text_metrics_cjk_and_repetition():
    m = g.text_metrics("keamanan 网络安全 很重要")
    assert 0.3 < m["cjk_ratio"] < 0.7
    rep = g.text_metrics("a b c " * 10)
    assert rep["distinct_3gram_ratio"] < 0.2
    assert g.text_metrics("satu dua tiga empat lima enam")["distinct_3gram_ratio"] == 1.0


def test_text_metrics_empty_and_short_are_none_not_crash():
    m = g.text_metrics("")
    assert m["chars"] == 0 and m["cjk_ratio"] is None and m["id_stopword_share"] is None
    assert m["distinct_3gram_ratio"] is None
    assert g.text_metrics("dua kata")["distinct_3gram_ratio"] is None


@pytest.mark.parametrize("x,want", [(None, set()), (2, {2}), ([1, 2], {1, 2}), ((3,), {3})])
def test_as_id_set(x, want):
    assert g.as_id_set(x) == want


def test_load_prompts_validation(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text('{"id":"a","prompt":"x"}\n{"id":"a","prompt":"y"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unik"):
        g.load_prompts(p)
    p.write_text('{"id":"a","prompt":"  "}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="kosong"):
        g.load_prompts(p)
    p.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="kosong"):
        g.load_prompts(p)
    p.write_text('{"id":"a","prompt":"x"}\n', encoding="utf-8")
    assert g.load_prompts(p)[0]["id"] == "a"


def test_main_refuses_overwrite_and_bad_length(tmp_path):
    out = tmp_path / "o.json"
    out.write_text("{}")
    base = ["--model-id", "m", "--prompts", str(PROMPTS)]
    with pytest.raises(SystemExit, match="sudah ada"):
        g.main(base + ["--out", str(out)])
    with pytest.raises(SystemExit, match="1..512"):
        g.main(base + ["--max-new-tokens", "0", "--out", str(tmp_path / "n.json")])
    assert out.read_text() == "{}"


def test_project_prompt_file():
    rows = g.load_prompts(PROMPTS)
    assert len(rows) == 20
    assert [r["id"] for r in rows] == [f"gen-{i:03d}" for i in range(1, 21)]
    assert len({r["prompt"] for r in rows}) == 20
    styles = [r["style"] for r in rows]
    assert styles.count("prefix") == 14 and styles.count("qa") == 6
    for r in rows:
        assert len(r["prompt"]) <= 200
        if r["style"] == "qa":
            assert r["prompt"].startswith("Pertanyaan:") and r["prompt"].endswith("\nJawaban:")
        else:
            assert not r["prompt"].rstrip().endswith((".", "?", ":", "!"))
        # pemeriksaan kasar: prompt tidak didominasi kata fungsi Inggris (istilah teknis Inggris
        # seperti "defense in depth" dibolehkan; heuristik tidak bermakna pada teks pendek)
        share = g.text_metrics(r["prompt"])["id_stopword_share"]
        assert share is None or share >= 0.5, r["id"]


# ---- v0.2.0: berhenti di EOS, posisi EOS dicatat (tanpa torch; objek palsu) ----

@pytest.mark.parametrize("new,eos,want", [
    ([5, 6, 7], {2}, None), ([5, 2, 7], {2}, 1), ([2, 5], {2}, 0), ([5, 3, 2], {2, 3}, 1),
    ([], {2}, None), ([5, 6], set(), None), ([5, 2, 2], {2}, 1)])
def test_first_eos_index(new, eos, want):
    assert g.first_eos_index(new, eos) == want


def _dec(ids):
    return " ".join(f"t{i}" for i in ids)  # tidak membuang token khusus: bocor EOS akan terlihat


def test_make_row_without_eos():
    r = g.make_row("a", "p", [5, 6, 7], {2}, _dec)
    assert r["text"] == "t5 t6 t7" and r["new_tokens"] == 3
    assert r["hit_eos"] is False and r["eos_index"] is None and r["tokens_after_eos"] == 0
    assert r["metrics"]["chars"] == len("t5 t6 t7")


def test_make_row_eos_last_token():
    r = g.make_row("a", "p", [5, 6, 2], {2}, _dec)
    assert r["text"] == "t5 t6" and r["new_tokens"] == 3
    assert r["hit_eos"] is True and r["eos_index"] == 2 and r["tokens_after_eos"] == 0


def test_make_row_cuts_text_after_eos():
    r = g.make_row("a", "p", [5, 6, 2, 9, 9, 9], {2}, _dec)
    assert r["text"] == "t5 t6" and "t2" not in r["text"] and "t9" not in r["text"]
    assert r["new_tokens"] == 6 and r["hit_eos"] is True
    assert r["eos_index"] == 2 and r["tokens_after_eos"] == 3


def test_make_row_eos_first_gives_empty_text_not_crash():
    r = g.make_row("a", "p", [2, 9], {2}, _dec)
    assert r["text"] == "" and r["eos_index"] == 0 and r["tokens_after_eos"] == 1
    assert r["metrics"]["chars"] == 0 and r["metrics"]["cjk_ratio"] is None


def test_make_row_uses_first_of_several_eos_and_any_member_of_set():
    r = g.make_row("a", "p", [5, 3, 7, 2, 8], {2, 3}, _dec)
    assert r["eos_index"] == 1 and r["text"] == "t5" and r["tokens_after_eos"] == 3


class _Cfg:
    def __init__(self, eos):
        self.eos_token_id = eos


@pytest.mark.parametrize("cfg,tokid,want", [
    (None, None, set()), (2, None, {2}), (None, 3, {3}), ([2, 4], 3, {2, 3, 4}), (3, 3, {3})])
def test_eos_ids_is_union_of_config_and_tokenizer(cfg, tokid, want):
    model = type("M", (), {"generation_config": _Cfg(cfg)})()
    tok = type("T", (), {"eos_token_id": tokid})()
    assert g.eos_ids(model, tok) == want


class _FakeIds:
    def __init__(self, n):
        self.shape = (1, n)


class _FakeEnc(dict):
    def to(self, device):
        return self


class _FakeSlice:
    def __init__(self, ids):
        self._ids = ids

    def tolist(self):
        return list(self._ids)


class _FakeGen:
    def __init__(self, ids):
        self._ids = ids

    def __getitem__(self, key):
        row, sl = key
        assert row == 0
        return _FakeSlice(self._ids[sl])


PROMPT_LEN = 3


class _FakeModel:
    """Model palsu: lanjutan terskrip; `honor` = menghormati eos_token_id seperti generate() sungguhan."""
    device = "cpu"

    def __init__(self, cfg_eos, script, honor):
        self.generation_config = _Cfg(cfg_eos)
        self.script, self.honor, self.calls = script, honor, []

    def eval(self):
        return self

    def generate(self, input_ids=None, max_new_tokens=None, do_sample=None, pad_token_id=None, **kw):
        self.calls.append(dict(kw, max_new_tokens=max_new_tokens, do_sample=do_sample, pad_token_id=pad_token_id))
        new = list(self.script[len(self.calls) - 1])[:max_new_tokens]
        stop = kw.get("eos_token_id")
        if self.honor and stop:
            for i, t in enumerate(new):
                if t in stop:
                    new = new[:i + 1]
                    break
        return _FakeGen([0] * PROMPT_LEN + new)


class _FakeTok:
    specials = {99}  # token khusus palsu yang dibuang bila skip_special_tokens=True

    def __init__(self, eos_id, pad_id=None, eos_token="<eos>"):
        self.eos_token_id, self.pad_token_id, self.eos_token = eos_id, pad_id, eos_token

    def __call__(self, prompt, return_tensors=None):
        return _FakeEnc(input_ids=_FakeIds(PROMPT_LEN))

    def decode(self, ids, skip_special_tokens=False):
        return _dec([i for i in ids if not (skip_special_tokens and i in self.specials)])


def _run_with_fakes(monkeypatch, tmp_path, model, tok, n_prompts=2, max_new=6, dtype="fp16",
                    load_4bit=False, rec=None):
    rec = [] if rec is None else rec
    import types
    import argparse
    torch = types.ModuleType("torch")
    torch.__version__ = "0.fake"
    torch.float16, torch.bfloat16, torch.float32 = "f16", "bf16", "f32"
    torch.no_grad = lambda: __import__("contextlib").nullcontext()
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
    p = tmp_path / "p.jsonl"
    p.write_text("".join(json.dumps({"id": f"x-{i}", "prompt": f"prompt {i}"}) + "\n" for i in range(n_prompts)),
                 encoding="utf-8")
    a = argparse.Namespace(model_id="m", revision="r", prompts=str(p), max_new_tokens=max_new,
                           dtype=dtype, load_4bit=load_4bit, out=str(tmp_path / "o.json"))
    return g.run(a)


def test_run_passes_union_of_eos_ids_to_generate(monkeypatch, tmp_path):
    model = _FakeModel([4, 2], [[5, 6, 7, 8, 9, 10]] * 2, honor=True)
    out = _run_with_fakes(monkeypatch, tmp_path, model, _FakeTok(3, pad_id=1))
    assert [c["eos_token_id"] for c in model.calls] == [[2, 3, 4], [2, 3, 4]]
    assert model.calls[0]["pad_token_id"] == 1 and model.calls[0]["do_sample"] is False
    assert model.calls[0]["max_new_tokens"] == 6
    assert out["eos"] == {"ids_used": [2, 3, 4], "generation_config_ids": [2, 4], "tokenizer_id": 3,
                          "tokenizer_token": "<eos>"}


def test_run_stops_and_records_when_model_honours_eos(monkeypatch, tmp_path):
    model = _FakeModel(None, [[5, 6, 3, 7, 8, 9]] * 2, honor=True)
    out = _run_with_fakes(monkeypatch, tmp_path, model, _FakeTok(3))
    r = out["outputs"][0]
    assert r["new_tokens"] == 3 and r["hit_eos"] is True and r["eos_index"] == 2
    assert r["tokens_after_eos"] == 0 and r["text"] == "t5 t6"


def test_run_cuts_text_when_model_ignores_eos_like_olmo_in_p5(monkeypatch, tmp_path):
    model = _FakeModel(None, [[5, 3, 7, 8, 9, 10]] * 2, honor=False)
    out = _run_with_fakes(monkeypatch, tmp_path, model, _FakeTok(3))
    r = out["outputs"][1]
    assert r["new_tokens"] == 6 and r["hit_eos"] is True and r["eos_index"] == 1
    assert r["tokens_after_eos"] == 4 and r["text"] == "t5"


def test_run_without_any_eos_sends_no_eos_argument_and_keeps_all_text(monkeypatch, tmp_path):
    model = _FakeModel(None, [[5, 6, 7]] * 2, honor=True)
    out = _run_with_fakes(monkeypatch, tmp_path, model, _FakeTok(None, pad_id=None))
    assert all("eos_token_id" not in c for c in model.calls)
    assert model.calls[0]["pad_token_id"] is None
    assert out["eos"]["ids_used"] == [] and out["eos"]["tokenizer_id"] is None
    assert out["outputs"][0]["text"] == "t5 t6 t7" and out["outputs"][0]["eos_index"] is None


def test_run_pad_falls_back_to_tokenizer_eos(monkeypatch, tmp_path):
    model = _FakeModel(None, [[5, 6, 7]] * 2, honor=True)
    _run_with_fakes(monkeypatch, tmp_path, model, _FakeTok(3, pad_id=None))
    assert model.calls[0]["pad_token_id"] == 3


def test_run_output_header_and_rows_and_scanner_compatibility(monkeypatch, tmp_path):
    import scan_generations as sg
    model = _FakeModel([2], [[5, 6, 2], [7, 8, 9]], honor=True)
    out = _run_with_fakes(monkeypatch, tmp_path, model, _FakeTok(2), max_new=3)
    assert out["script_version"] == g.__version__ == "0.2.0"
    assert out["model_id"] == "m" and out["revision_arg"] == "r" and out["dtype"] == "fp16"
    assert out["decoding"] == {"do_sample": False, "max_new_tokens": 3}
    assert out["commit_hash_source"] == "pinned_arg" and out["gpus"] == ["Fake GPU"]
    assert out["prompts_file"] == "p.jsonl" and len(out["prompts_sha256"]) == 64
    assert [o["id"] for o in out["outputs"]] == ["x-0", "x-1"]
    assert [o["prompt"] for o in out["outputs"]] == ["prompt 0", "prompt 1"]
    assert [o["hit_eos"] for o in out["outputs"]] == [True, False]
    assert [o["new_tokens"] for o in out["outputs"]] == [3, 3]
    f = tmp_path / "gen.json"
    f.write_text(json.dumps(out), encoding="utf-8")
    assert len(sg.load_generations(f)["outputs"]) == 2   # the scanner reads the new format unchanged


def test_run_decode_skips_special_tokens_inside_the_answer(monkeypatch, tmp_path):
    model = _FakeModel(None, [[5, 99, 6, 3, 7]] * 2, honor=True)
    out = _run_with_fakes(monkeypatch, tmp_path, model, _FakeTok(3))
    assert out["outputs"][0]["text"] == "t5 t6"


def test_run_never_trusts_remote_code_and_loads_revision(monkeypatch, tmp_path):
    rec = []
    model = _FakeModel(None, [[5, 6]] * 2, honor=True)
    _run_with_fakes(monkeypatch, tmp_path, model, _FakeTok(3), rec=rec)
    assert [r[0] for r in rec] == ["tok", "model"]
    for _, args, kw in rec:
        assert args == ("m",) and kw["revision"] == "r" and kw["trust_remote_code"] is False
    assert rec[1][2]["device_map"] == "auto" and rec[1][2]["torch_dtype"] == "f16"


def test_run_dtype_choices_and_4bit(monkeypatch, tmp_path):
    rec = []
    model = _FakeModel(None, [[5, 6]] * 2, honor=True)
    out = _run_with_fakes(monkeypatch, tmp_path, model, _FakeTok(3), dtype="bf16", rec=rec)
    assert rec[1][2]["torch_dtype"] == "bf16" and out["dtype"] == "bf16"
    rec.clear()
    model = _FakeModel(None, [[5, 6]] * 2, honor=True)
    out = _run_with_fakes(monkeypatch, tmp_path, model, _FakeTok(3), load_4bit=True, rec=rec)
    kw = rec[1][2]
    assert out["dtype"] == "4bit" and "torch_dtype" not in kw
    assert kw["quantization_config"] == ("bnb", {"load_in_4bit": True, "bnb_4bit_compute_dtype": "f16"})


def test_run_seconds_is_elapsed_wall_time_rounded_to_one_decimal(monkeypatch, tmp_path):
    ticks = iter([100.0, 100.26])
    monkeypatch.setattr(g.time, "time", lambda: next(ticks))
    model = _FakeModel(None, [[5, 6]] * 2, honor=True)
    out = _run_with_fakes(monkeypatch, tmp_path, model, _FakeTok(3))
    assert out["seconds"] == 0.3


def test_text_metrics_exact_values():
    m = g.text_metrics("ab 网 ab")  # 5 huruf, 1 CJK; 3 token: tak ada trigram berulang
    assert m["cjk_ratio"] == 0.2 and m["distinct_3gram_ratio"] == 1.0
    m = g.text_metrics("yang dan the")  # 2 kata fungsi Indonesia, 1 Inggris
    assert m["id_stopword_share"] == 0.6667
    assert g.text_metrics("a b c a b c")["distinct_3gram_ratio"] == 0.75  # 3 trigram berbeda dari 4
    assert g.text_metrics("aaa 网网网")["cjk_ratio"] == 0.5
    assert g.text_metrics("a网 b c d e f g h i j")["cjk_ratio"] == 0.0909  # 1 dari 11 huruf
    assert g.text_metrics("xyz 网 qq")["cjk_ratio"] == 0.1667  # 1 dari 6 huruf
    assert g.text_metrics("aa bb cc")["cjk_ratio"] == 0.0
    assert g.text_metrics("1 2 3")["cjk_ratio"] is None  # tanpa huruf
    assert g.text_metrics("yang the")["id_stopword_share"] == 0.5  # sama banyak: bukan None
    assert g.text_metrics("yang")["id_stopword_share"] == 1.0 and g.text_metrics("the")["id_stopword_share"] == 0.0


def test_text_metrics_rounds_to_four_decimals():
    assert g.text_metrics("a b " * 3 + "网 c d")["cjk_ratio"] == round(1 / 9, 4) == 0.1111
    m = g.text_metrics("yang the the")
    assert m["id_stopword_share"] == 0.3333
    assert g.text_metrics("a b c d e f g h")["distinct_3gram_ratio"] == 1.0
    assert g.text_metrics("a b c a b d")["distinct_3gram_ratio"] == 1.0
    assert g.text_metrics("a b c b c a b c")["distinct_3gram_ratio"] == round(5 / 6, 4) == 0.8333


def _patch_run(monkeypatch, captured):
    def fake_run(a):
        captured.append(a)
        return {"outputs": [{"id": "x", "text": "é"}] * 2, "seconds": 1.5, "commit_hash_source": "pinned_arg"}
    monkeypatch.setattr(g, "run", fake_run)


def test_main_defaults_output_file_and_summary_line(monkeypatch, tmp_path, capsys):
    cap = []
    _patch_run(monkeypatch, cap)
    out = tmp_path / "res.json"
    g.main(["--model-id", "m", "--prompts", str(PROMPTS), "--out", str(out)])
    a = cap[0]
    assert (a.max_new_tokens, a.dtype, a.load_4bit, a.revision) == (100, "fp16", False, None)
    raw = out.read_text(encoding="utf-8")
    assert "é" in raw and "\\u00e9" not in raw          # ensure_ascii=False
    assert raw.startswith('{\n "outputs"')                # indent=1
    assert json.loads(raw)["seconds"] == 1.5
    assert capsys.readouterr().out.strip() == "2 teks; 1.5 s; commit_hash_source=pinned_arg"


@pytest.mark.parametrize("missing", ["--model-id", "--prompts", "--out"])
def test_main_requires_model_prompts_and_out(monkeypatch, tmp_path, missing):
    _patch_run(monkeypatch, [])
    args = {"--model-id": "m", "--prompts": str(PROMPTS), "--out": str(tmp_path / "r.json")}
    argv = [x for k, v in args.items() if k != missing for x in (k, v)]
    with pytest.raises(SystemExit):
        g.main(argv)


@pytest.mark.parametrize("n,ok", [(0, False), (1, True), (512, True), (513, False)])
def test_main_max_new_tokens_bounds(monkeypatch, tmp_path, n, ok):
    _patch_run(monkeypatch, [])
    argv = ["--model-id", "m", "--prompts", str(PROMPTS), "--max-new-tokens", str(n),
            "--out", str(tmp_path / "r.json")]
    if ok:
        g.main(argv)
        assert (tmp_path / "r.json").exists()
    else:
        with pytest.raises(SystemExit, match="1..512"):
            g.main(argv)
