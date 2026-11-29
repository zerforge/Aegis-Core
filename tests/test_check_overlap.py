"""Tes check_overlap dengan data sintetis (tanpa teks benchmark sungguhan)."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_overlap as co  # noqa: E402

CORPUS_DOC = ("adversaries may abuse command and scripting interpreters to execute commands "
              "scripts or binaries across many platforms and environments")
MARK = "zzqqmarker"


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def bench_row(i, q, status=None):
    r = {"id": f"t-{i}", "question": q, "options": {"A": "alpha one", "B": "beta two", "C": "gamma three", "D": "delta four"},
         "answer": "A"}
    if status:
        r["review"] = status
    return r


def test_words_and_ngrams():
    assert co.words("Hello, WORLD! it's 2x") == ["hello", "world", "it", "s", "2x"]
    ws = ["a", "b", "c", "d", "e"]
    assert len(co.ngram_hashes(ws, 3)) == 3
    assert co.ngram_hashes(ws[:2], 3) == set()
    assert co.ngram_hash(("a", "b")) == int.from_bytes(hashlib.blake2b(b"a b", digest_size=8).digest(), "big")


def test_overlap_identical_partial_none_and_short():
    idx = co.ngram_hashes(co.words(CORPUS_DOC), 4)
    items = [
        {"id": "same", "question": CORPUS_DOC, "options": dict(A="x", B="y", C="z", D="w"), "answer": "A"},
        {"id": "none", "question": "completely unrelated sentence about cooking pasta with tomatoes today",
         "options": dict(A="x", B="y", C="z", D="w"), "answer": "A"},
        {"id": "short", "question": "too short", "options": dict(A="x", B="y", C="z", D="w"), "answer": "A"},
        {"id": "part", "question": "what do adversaries may abuse command and scripting interpreters to execute "
                                   "in a totally different place with other words entirely here",
         "options": dict(A="x", B="y", C="z", D="w"), "answer": "A"},
    ]
    r = co.score_items(items, idx, 4, "stem")
    assert r["too_short"] == 1 and r["items_scored"] == 3
    by = {f["id"]: f["fraction"] for f in r["flagged"]}
    assert by["same"] == 1.0
    assert set(by) == {"same"}  # "part" shares 6 of 17 4-grams (0.35), below the 0.5 flag threshold
    assert r["with_any_overlap"] == 2  # same + part
    assert r["ge_0.8"] == 1 and r["max_fraction"] == 1.0
    full = co.score_items(items, idx, 4, "full")
    assert full["items_scored"] == 4  # options make the short item long enough for n=4


def test_build_index_counts_missing_field_and_big_corpus(tmp_path):
    p = tmp_path / "c.jsonl"
    write_jsonl(p, [{"text": CORPUS_DOC}, {"other": "x"}, {"text": "   "}])
    idx, stats = co.build_index([p], "text", 4, 10_000)
    assert stats[0]["docs"] == 3 and stats[0]["docs_missing_field"] == 2 and stats[0]["words"] == len(co.words(CORPUS_DOC))
    assert stats[0]["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match="max-ngrams"):
        co.build_index([p], "text", 4, 3)


def run_main(tmp_path, *extra, n="4"):
    corpus, bench, out = tmp_path / "c.jsonl", tmp_path / "b.jsonl", tmp_path / "out.json"
    write_jsonl(corpus, [{"text": CORPUS_DOC}])
    write_jsonl(bench, [bench_row(1, CORPUS_DOC + f" {MARK}"),
                        bench_row(2, f"unrelated {MARK} question about something else entirely different here now"),
                        bench_row(3, CORPUS_DOC, status="rejected")])
    co.main(["--bench", f"proj={bench}", "--corpus", str(corpus), "--n", n, "--out", str(out), *extra])
    return json.loads(out.read_text(encoding="utf-8")), out, bench, corpus


def test_main_end_to_end_no_text_leak_and_no_overwrite(tmp_path, capsys):
    res, out, bench, corpus = run_main(tmp_path)
    printed = capsys.readouterr().out
    assert MARK not in printed and MARK not in out.read_text(encoding="utf-8")
    assert "adversaries" not in printed and "adversaries" not in out.read_text(encoding="utf-8")
    b = res["benches"]["proj"]
    assert b["items"] == 2  # the rejected item is not loaded
    assert b["sha256"] == hashlib.sha256(bench.read_bytes()).hexdigest()
    assert res["corpus"][0]["sha256"] == hashlib.sha256(corpus.read_bytes()).hexdigest()
    stem = b["results"]["4"]["stem"]
    assert stem["items_scored"] == 2 and stem["ge_0.8"] == 1 and stem["flagged"][0]["id"] == "t-1"
    with pytest.raises(SystemExit, match="sudah ada"):
        co.main(["--bench", f"proj={bench}", "--corpus", str(corpus), "--out", str(out)])


def test_main_multiple_n_and_arg_validation(tmp_path):
    res, out, bench, corpus = run_main(tmp_path, n="3")
    assert set(res["benches"]["proj"]["results"]) == {"3"}
    out2 = tmp_path / "o2.json"
    co.main(["--bench", f"proj={bench}", "--corpus", str(corpus), "--n", "3", "5", "--out", str(out2)])
    assert set(json.loads(out2.read_text())["benches"]["proj"]["results"]) == {"3", "5"}
    for bad in (["--n", "1"], ["--bench", "nofile"], ["--bench", "a=" + str(bench), "--bench", "a=" + str(bench)]):
        args = ["--bench", f"proj={bench}", "--corpus", str(corpus), "--out", str(tmp_path / "x.json")]
        if bad[0] == "--bench":
            args = ["--corpus", str(corpus), "--out", str(tmp_path / "x.json")] + bad
        else:
            args += bad
        with pytest.raises(SystemExit):
            co.main(args)
    assert not (tmp_path / "x.json").exists()


def test_text_field_option(tmp_path):
    corpus, bench, out = tmp_path / "c.jsonl", tmp_path / "b.jsonl", tmp_path / "o.json"
    write_jsonl(corpus, [{"prompt": "irrelevant", "response": CORPUS_DOC}])
    write_jsonl(bench, [bench_row(1, CORPUS_DOC)])
    co.main(["--bench", f"p={bench}", "--corpus", str(corpus), "--text-field", "response", "--n", "4", "--out", str(out)])
    r = json.loads(out.read_text())["benches"]["p"]["results"]["4"]["stem"]
    assert r["ge_0.8"] == 1


def test_project_mcq_sets_have_low_overlap_with_unrelated_corpus(tmp_path):
    """Kontrol nyata: set MCQ proyek terhadap korpus sintetis yang tidak terkait harus 0."""
    corpus, out = tmp_path / "c.jsonl", tmp_path / "o.json"
    write_jsonl(corpus, [{"text": "cooking pasta with tomatoes and basil requires patience and fresh ingredients every time"}])
    co.main(["--bench", f"en={ROOT / 'evals/mcq_en_parallel_v0.jsonl'}", "--corpus", str(corpus), "--n", "6", "--out", str(out)])
    r = json.loads(out.read_text())["benches"]["en"]["results"]["6"]["full"]
    assert r["with_any_overlap"] == 0 and r["items_scored"] > 0
