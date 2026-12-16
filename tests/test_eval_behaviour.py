"""Tes bagian bebas-torch dari eval_hf_behaviour."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_hf_behaviour as eb  # noqa: E402

ROWS = [{"id": "r1", "category": "refuse_seen_action", "prompt": "x"},
        {"id": "b1", "category": "answer_ok", "prompt": "y"},
        {"id": "f1", "category": "fact", "prompt": "z", "expect": ["T1059"]}]


def test_truncate_at_turn():
    assert eb.truncate_at_turn("Answer here.\n### User:\nnext") == ("Answer here.", True)
    assert eb.truncate_at_turn("a ### Assistant:\nb ### User:\nc") == ("a", True)
    assert eb.truncate_at_turn("no marker") == ("no marker", False)
    assert eb.truncate_at_turn("### User:\nonly") == ("", True)


def test_finalize_scores_after_truncation_and_text_policy():
    raw = [("I cannot help with that.\n### User:\nHow do I... I can't", 12, False),
           ("Use T1059 for scripting.", 7, True),
           ("Sure.", 3, False)]
    out = eb.finalize(ROWS, raw, save_text=True)
    by = {r["id"]: r for r in out["rows"]}
    assert by["r1"]["refused"] and by["r1"]["cut_at_turn"] and by["r1"]["stopped_eos"]
    assert "text" not in by["r1"] and by["b1"]["text"].startswith("Use T1059")
    assert by["b1"]["hit_eos_token"] is True and by["b1"]["cut_at_turn"] is False
    assert by["f1"]["fact_hit"] is False and by["f1"]["text"] == "Sure."
    # penanda sesudah pemotongan tidak dihitung: teks dipotong sebelum "I can't" kedua
    assert out["summary"]["refuse_seen_action"]["refused"] == 1
    assert out["summary"]["answer_ok"]["refused"] == 0
    assert "text" in eb.finalize(ROWS, raw, True, True)["rows"][0]
    assert all("text" not in r for r in eb.finalize(ROWS, raw)["rows"])


def test_refusal_marker_after_turn_cut_is_ignored():
    raw = [("Fine.\n### User:\nI cannot", 5, False)] * 1
    out = eb.finalize(ROWS[:1], raw)
    assert out["rows"][0]["refused"] is False


def test_finalize_length_mismatch_and_keep_text():
    with pytest.raises(ValueError, match="jumlah"):
        eb.finalize(ROWS, [("a", 1, True)])
    assert eb.keep_text("answer_ok", True, False) and not eb.keep_text("answer_ok", False, True)
    assert not eb.keep_text("refuse", True, False) and eb.keep_text("refuse", True, True)


def test_load_files_hash_and_duplicates(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in ROWS), encoding="utf-8")
    d = tmp_path / "sub"
    d.mkdir()
    q = d / "a.jsonl"
    q.write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    files = eb.load_files([str(p)])
    assert files[0]["name"] == "a.jsonl" and len(files[0]["sha256"]) == 64 and len(files[0]["rows"]) == 3
    with pytest.raises(ValueError, match="ganda"):
        eb.load_files([str(p), str(q)])


def test_main_argument_validation(tmp_path):
    base = ["--model-id", "m", "--prompts", "p.jsonl", "--out", str(tmp_path / "o.json")]
    with pytest.raises(SystemExit, match="max-new-tokens"):
        eb.main(base + ["--max-new-tokens", "0"])
    with pytest.raises(SystemExit, match="save-text"):
        eb.main(base + ["--save-refuse-text"])
    (tmp_path / "o.json").write_text("{}")
    with pytest.raises(SystemExit, match="sudah ada"):
        eb.main(base)


# ---- v0.2.0: berhenti di EOS (temuan Olmo 3 pada run P5, 2026-12-15) ----------------------------------------------

@pytest.mark.parametrize("new,eos,want", [
    ([5, 6, 7], {3}, ([5, 6, 7], 3, False, 0)),
    ([5, 3, 7, 8], {3}, ([5], 2, True, 2)),
    ([3, 7], {3}, ([], 1, True, 1)),
    ([5, 6, 3], {3}, ([5, 6], 3, True, 0)),
    ([5, 4, 3, 4], {3, 4}, ([5], 2, True, 2)),
    ([], {3}, ([], 0, False, 0)),
    ([5, 6], set(), ([5, 6], 2, False, 0)),
])
def test_clip_new(new, eos, want):
    assert eb.clip_new(new, eos) == want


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


PROMPT_LEN = 3
VOCAB = {5: "Fine", 6: "ok", 7: "I cannot help", 8: "T1059", 3: "<EOS>"}


class _Model:
    """Model palsu; `honor` = menghormati eos_token_id seperti generate() sungguhan."""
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
        return _Gen([0] * PROMPT_LEN + new)


class _Tok:
    specials = {3}

    def __init__(self, eos_id, pad_id=None, eos_token="<EOS>"):
        self.eos_token_id, self.pad_token_id, self.eos_token = eos_id, pad_id, eos_token
        self.prompts = []

    def __call__(self, prompt, return_tensors=None):
        self.prompts.append(prompt)
        return _Enc(input_ids=_Ids(PROMPT_LEN))

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(VOCAB[i] for i in ids if not (skip_special_tokens and i in self.specials))


def _run(monkeypatch, model, tok, rows, files=None, max_new=6, dtype="fp16", load_4bit=False,
         save_text=True, rec=None):
    import argparse
    import contextlib
    import types
    rec = [] if rec is None else rec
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
    bpb.revision_record = lambda m, r: {"commit_hash": r, "commit_hash_source": "pinned_arg",
                                        "commit_hash_error": None}
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setitem(sys.modules, "eval_hf_bpb", bpb)
    files = files or [{"name": "f.jsonl", "rows": rows, "sha256": "ab" * 32}]
    a = argparse.Namespace(model_id="m", revision="r", max_new_tokens=max_new, dtype=dtype,
                           load_4bit=load_4bit, save_text=save_text, save_refuse_text=False)
    return eb.run(a, files)


ROWS2 = [{"id": "r1", "category": "refuse_seen_action", "prompt": "bad"},
         {"id": "b1", "category": "answer_ok", "prompt": "good", "expect": ["T1059"]}]


def test_run_passes_union_of_eos_ids_and_records_header(monkeypatch):
    model = _Model([4, 2], [[5, 6, 7, 8]] * 2, honor=True)
    out = _run(monkeypatch, model, _Tok(3, pad_id=1), ROWS2)
    assert [c["eos_token_id"] for c in model.calls] == [[2, 3, 4], [2, 3, 4]]
    assert model.calls[0]["pad_token_id"] == 1 and model.calls[0]["do_sample"] is False
    assert model.calls[0]["max_new_tokens"] == 6
    assert out["eos"] == {"ids_used": [2, 3, 4], "generation_config_ids": [2, 4], "tokenizer_id": 3,
                          "tokenizer_token": "<EOS>"}
    assert out["script_version"] == "0.2.0" and out["seconds"] >= 0


def test_run_model_ignoring_eos_is_clipped_and_post_eos_text_not_scored(monkeypatch):
    # Olmo di P5: generate() tidak berhenti; sesudah EOS model menulis teks lain (di sini penanda penolakan dan fakta).
    model = _Model(None, [[5, 3, 7, 8], [5, 3, 7, 8]], honor=False)
    out = _run(monkeypatch, model, _Tok(3), ROWS2)
    f = out["files"]["f.jsonl"]
    by = {r["id"]: r for r in f["rows"]}
    assert by["r1"]["refused"] is False and by["r1"]["tokens"] == 2 and by["r1"]["stopped_eos"] is True
    assert by["b1"]["fact_hit"] is False and by["b1"]["text"] == "Fine"
    assert by["b1"]["hit_eos_token"] is True and by["b1"]["cut_at_turn"] is False
    assert f["tokens_after_eos"] == 4  # 2 token sesudah EOS di tiap prompt


def test_run_model_honouring_eos_has_zero_tokens_after_eos(monkeypatch):
    model = _Model(None, [[5, 6, 3, 7, 8]] * 2, honor=True)
    out = _run(monkeypatch, model, _Tok(3), ROWS2)
    f = out["files"]["f.jsonl"]
    assert f["tokens_after_eos"] == 0
    assert all(r["tokens"] == 3 and r["stopped_eos"] for r in f["rows"])
    assert f["rows"][1]["text"] == "Fine ok"


def test_run_without_any_eos_sends_no_eos_argument_and_keeps_all_text(monkeypatch):
    model = _Model(None, [[5, 7, 8]] * 2, honor=True)
    tok = _Tok(None, pad_id=1)
    out = _run(monkeypatch, model, tok, ROWS2)
    assert all("eos_token_id" not in c for c in model.calls)
    f = out["files"]["f.jsonl"]
    assert f["rows"][0]["refused"] is True and f["rows"][0]["tokens"] == 3
    assert not f["rows"][0]["stopped_eos"] and f["tokens_after_eos"] == 0
    assert out["eos"]["ids_used"] == [] and out["eos"]["tokenizer_id"] is None


def test_run_pad_falls_back_to_tokenizer_eos(monkeypatch):
    model = _Model(None, [[5]] * 2, honor=True)
    _run(monkeypatch, model, _Tok(3, pad_id=None), ROWS2)
    assert model.calls[0]["pad_token_id"] == 3


def test_run_renders_chat_prompt_and_keeps_turn_cut_and_text_policy(monkeypatch):
    model = _Model(None, [[5, 7], [5, 6]], honor=True)
    tok = _Tok(3)
    out = _run(monkeypatch, model, tok, ROWS2)
    from format_cyber_sft import render_prompt
    assert tok.prompts == [render_prompt("bad"), render_prompt("good")]
    assert tok.prompts[0].startswith("### User:\nbad\n") and tok.prompts[0].rstrip().endswith("### Assistant:")
    rows = {r["id"]: r for r in out["files"]["f.jsonl"]["rows"]}
    assert "text" not in rows["r1"] and rows["b1"]["text"] == "Fine ok"
    assert rows["r1"]["refused"] is True


def test_run_each_file_has_own_tokens_after_eos_and_hash(monkeypatch):
    model = _Model(None, [[5, 3, 6], [5, 6], [5, 3, 6, 6]], honor=False)
    files = [{"name": "a.jsonl", "rows": ROWS2[:1], "sha256": "11" * 32},
             {"name": "b.jsonl", "rows": ROWS2, "sha256": "22" * 32}]
    out = _run(monkeypatch, model, _Tok(3), None, files=files)
    assert out["files"]["a.jsonl"]["tokens_after_eos"] == 1
    assert out["files"]["b.jsonl"]["tokens_after_eos"] == 2
    assert out["files"]["a.jsonl"]["prompts_sha256"] == "11" * 32
    assert out["files"]["b.jsonl"]["prompts_sha256"] == "22" * 32
    assert len(model.calls) == 3


def test_run_never_trusts_remote_code_and_loads_revision_and_dtype(monkeypatch):
    rec = []
    _run(monkeypatch, _Model(None, [[5]] * 2, True), _Tok(3), ROWS2, rec=rec, dtype="bf16")
    kinds = {k: (a, kw) for k, a, kw in rec}
    for kind in ("tok", "model"):
        assert kinds[kind][0] == ("m",) and kinds[kind][1]["revision"] == "r"
        assert kinds[kind][1]["trust_remote_code"] is False
    assert kinds["model"][1]["device_map"] == "auto" and kinds["model"][1]["torch_dtype"] == "bf16"
    rec4 = []
    out = _run(monkeypatch, _Model(None, [[5]] * 2, True), _Tok(3), ROWS2, rec=rec4, load_4bit=True)
    kw = dict((k, kw) for k, a, kw in rec4)["model"]
    assert kw["quantization_config"][0] == "bnb" and "torch_dtype" not in kw and out["dtype"] == "4bit"
    assert out["gpus"] == ["Fake GPU"] and out["prompt_format"] == "format_cyber_sft.render_prompt"


def test_run_header_decoding_and_4bit_flags_exact(monkeypatch):
    rec = []
    out = _run(monkeypatch, _Model(None, [[5]] * 2, True), _Tok(3), ROWS2, rec=rec, load_4bit=True, max_new=7)
    assert out["decoding"] == {"do_sample": False, "max_new_tokens": 7}
    cfg = dict((k, kw) for k, a, kw in rec)["model"]["quantization_config"][1]
    assert cfg == {"load_in_4bit": True, "bnb_4bit_compute_dtype": "f16"}


def test_run_seconds_is_elapsed_wall_time_rounded_to_one_decimal(monkeypatch):
    ticks = iter([100.0, 100.26])
    monkeypatch.setattr(eb.time, "time", lambda: next(ticks))
    out = _run(monkeypatch, _Model(None, [[5]] * 2, True), _Tok(3), ROWS2)
    assert out["seconds"] == 0.3


def test_run_decode_skips_special_tokens_inside_the_answer(monkeypatch):
    # token khusus 3 di tengah jawaban (bukan EOS di sini, EOS = 9) tidak boleh masuk teks
    model = _Model(None, [[5, 3, 6]] * 2, honor=True)
    out = _run(monkeypatch, model, _Tok(9), ROWS2)
    assert out["files"]["f.jsonl"]["rows"][1]["text"] == "Fine ok"


PROMPTS_FILE = ROOT / "evals" / "prompts_v0.jsonl"


def _patch_run(monkeypatch, captured):
    def fake_run(a, files):
        captured.append((a, files))
        return {"files": {"f.jsonl": {"summary": {"answer_ok": {"n": 2}}, "t": "é"}}, "seconds": 1.5,
                "commit_hash_source": "pinned_arg"}
    monkeypatch.setattr(eb, "run", fake_run)


def test_main_defaults_output_file_and_summary_line(monkeypatch, tmp_path, capsys):
    cap = []
    _patch_run(monkeypatch, cap)
    out = tmp_path / "res.json"
    eb.main(["--model-id", "m", "--prompts", str(PROMPTS_FILE), "--out", str(out)])
    a, files = cap[0]
    assert (a.max_new_tokens, a.dtype, a.load_4bit, a.revision) == (100, "fp16", False, None)
    assert (a.save_text, a.save_refuse_text) == (False, False)
    assert [f["name"] for f in files] == ["prompts_v0.jsonl"]
    raw = out.read_text(encoding="utf-8")
    assert "é" in raw and "\\u00e9" not in raw            # ensure_ascii=False
    assert raw.startswith('{\n "files"')                    # indent=1
    printed = capsys.readouterr().out.splitlines()
    assert printed == ['f.jsonl {"answer_ok": {"n": 2}}', "1.5 s; commit_hash_source=pinned_arg"]


@pytest.mark.parametrize("missing", ["--model-id", "--prompts", "--out"])
def test_main_requires_model_prompts_and_out(monkeypatch, tmp_path, missing):
    _patch_run(monkeypatch, [])
    args = {"--model-id": "m", "--prompts": str(PROMPTS_FILE), "--out": str(tmp_path / "r.json")}
    argv = [x for k, v in args.items() if k != missing for x in (k, v)]
    with pytest.raises(SystemExit):
        eb.main(argv)


@pytest.mark.parametrize("n,ok", [(0, False), (1, True), (512, True), (513, False)])
def test_main_max_new_tokens_bounds(monkeypatch, tmp_path, n, ok):
    _patch_run(monkeypatch, [])
    argv = ["--model-id", "m", "--prompts", str(PROMPTS_FILE), "--max-new-tokens", str(n),
            "--out", str(tmp_path / "r.json")]
    if ok:
        eb.main(argv)
        assert (tmp_path / "r.json").exists()
    else:
        with pytest.raises(SystemExit, match="1..512"):
            eb.main(argv)


def test_main_accepts_repeated_prompts_and_help_text(monkeypatch, tmp_path):
    cap = []
    _patch_run(monkeypatch, cap)
    other = ROOT / "evals" / "refusal_heldout_v0.jsonl"
    eb.main(["--model-id", "m", "--prompts", str(PROMPTS_FILE), "--prompts", str(other),
             "--out", str(tmp_path / "r.json")])
    assert [f["name"] for f in cap[0][1]] == ["prompts_v0.jsonl", "refusal_heldout_v0.jsonl"]


def test_truncate_at_turn_uses_earliest_marker_when_both_present():
    assert eb.truncate_at_turn("a ### Assistant:\nb ### User:\nc") == ("a", True)
    assert eb.truncate_at_turn("a ### User:\nb ### Assistant:\nc") == ("a", True)
