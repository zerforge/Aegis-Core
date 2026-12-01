"""Tes check_neardup dengan korpus sintetis (tanpa data nyata)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_neardup as nd  # noqa: E402


def doc(tag, n=60):
    return " ".join(f"{tag}w{i}" for i in range(n))


def write(path, texts, field="text"):
    path.write_text("".join(json.dumps({field: t} if isinstance(t, str) else t) + "\n" for t in texts),
                    encoding="utf-8")
    return str(path)


def run(tmp_path, train, evals, extra=(), field="text"):
    t = write(tmp_path / "train.jsonl", train, field if "," not in field else "text")
    e = write(tmp_path / "eval.jsonl", evals, field if "," not in field else "text")
    return nd.main(["--train", t, "--eval", e, "--field", field, *extra])


def test_exact_near_contained_and_unrelated(tmp_path):
    base = doc("a")
    words = base.split()
    near = " ".join(words[:30] + ["CHANGED"] + words[31:])           # satu kata diganti
    longer = base + " " + doc("pad", 200)                              # eval adalah bagian dari dokumen latih
    train = [base, near, longer, doc("zzz")]
    evals = [base, near + " ", doc("a", 60).upper(), doc("qq"), "x y"]  # "x y" terlalu pendek
    r = run(tmp_path, train, evals)
    assert r["eval_docs_compared"] == 4 and r["eval_files"][0]["too_short"] == 1
    h = r["best_jaccard_histogram"]
    assert h["1.0"] == 3 and h["none"] == 1          # base, versi huruf besar, near+spasi; satu tak terkait
    pairs = {(p["eval_line"]): p for p in r["top_pairs"]}
    assert pairs[1]["jaccard"] == 1.0 and pairs[1]["train_line"] == 1
    # eval baris 2 = near + " ": paling mirip dengan dokumen near (baris 2 latih), jaccard 1.0
    assert pairs[2]["jaccard"] == 1.0 and pairs[2]["train_line"] == 2
    assert r["eval_docs_with_jaccard_at_least"][">=0.95"] == 3 and r["eval_docs_with_jaccard_at_least"][">=0.5"] == 3


def test_one_word_change_gives_partial_similarity(tmp_path):
    words = doc("a").split()
    changed = " ".join(words[:30] + ["CHANGED"] + words[31:])
    r = run(tmp_path, [doc("a")], [changed])
    p = r["top_pairs"][0]
    # 56 shingle, 5 rusak: bersama 51, gabungan 61 -> 0.836; containment 51/56
    assert abs(p["jaccard"] - 51 / 61) < 1e-3 and abs(p["containment_of_eval"] - 51 / 56) < 1e-3
    assert r["eval_docs_with_jaccard_at_least"] == {">=0.5": 1, ">=0.8": 1, ">=0.95": 0}


def test_containment_catches_eval_inside_longer_train_doc(tmp_path):
    base = doc("a")
    r = run(tmp_path, [base + " " + doc("pad", 400)], [base])
    p = r["top_pairs"][0]
    assert p["jaccard"] < 0.2 and p["containment_of_eval"] == 1.0
    assert r["eval_docs_with_containment_at_least"] == {">=0.8": 1, ">=0.95": 1}
    assert r["eval_docs_with_jaccard_at_least"][">=0.5"] == 0


def test_best_match_is_the_highest_jaccard_and_line_numbers_are_reported(tmp_path):
    words = doc("a").split()
    near = " ".join(words[:10] + ["X"] + words[11:])
    r = run(tmp_path, [doc("zz"), near, doc("a")], [doc("a")])
    p = r["top_pairs"][0]
    assert p["jaccard"] == 1.0 and p["train_line"] == 3 and p["eval_line"] == 1


def test_missing_and_short_are_counted_not_hidden(tmp_path):
    t = write(tmp_path / "t.jsonl", [doc("a"), {"other": "no text field"}, "tiny doc"])
    e = write(tmp_path / "e.jsonl", [doc("a"), {"text": ""}, "two words"])
    r = nd.main(["--train", t, "--eval", e])
    assert r["train_files"][0] == {**r["train_files"][0], "docs": 3, "missing": 1, "too_short": 1, "compared": 1}
    assert (r["eval_files"][0]["missing"], r["eval_files"][0]["too_short"], r["eval_files"][0]["compared"]) == (1, 1, 1)
    assert r["eval_docs_compared"] == 1


def test_multiple_fields_are_joined_and_n_is_configurable(tmp_path):
    pr, rs = "how do i reset my password quickly", "open settings then choose reset password option"
    row = {"prompt": pr, "response": rs}
    t = write(tmp_path / "t.jsonl", [row, {"prompt": "unrelated question here for padding words", "response": "other answer text for filler"}])
    e = write(tmp_path / "e.jsonl", [row])
    r = nd.main(["--train", t, "--eval", e, "--field", "prompt,response", "--n", "3"])
    assert r["best_jaccard_histogram"]["1.0"] == 1 and r["fields"] == ["prompt", "response"]
    r2 = nd.main(["--train", t, "--eval", e, "--field", "prompt", "--n", "3"])  # hanya kolom prompt
    assert r2["best_jaccard_histogram"]["1.0"] == 1
    with pytest.raises(SystemExit, match="tidak ada dokumen evaluasi"):
        nd.main(["--train", t, "--eval", e, "--field", "prompt,absent"])


def test_output_contains_no_document_text_and_is_deterministic(tmp_path):
    train, evals = [doc("secretterm"), doc("other")], [doc("secretterm"), doc("different")]
    t = write(tmp_path / "t.jsonl", train)
    e = write(tmp_path / "e.jsonl", evals)
    o1, o2 = tmp_path / "o1.json", tmp_path / "o2.json"
    nd.main(["--train", t, "--eval", e, "--out", str(o1)])
    nd.main(["--train", t, "--eval", e, "--out", str(o2)])
    assert o1.read_text() == o2.read_text()
    assert "secretterm" not in o1.read_text()
    data = json.loads(o1.read_text())
    assert data["eval_files"][0]["sha256"] and data["train_files"][0]["file"] == "t.jsonl"


def test_refusals(tmp_path):
    f = write(tmp_path / "same.jsonl", [doc("a")])
    copy = write(tmp_path / "copy.jsonl", [doc("a")])
    other = write(tmp_path / "other.jsonl", [doc("b")])
    with pytest.raises(SystemExit, match="berkas yang sama"):
        nd.main(["--train", f, "--eval", f])
    with pytest.raises(SystemExit, match="identik"):
        nd.main(["--train", f, "--eval", copy])
    with pytest.raises(SystemExit, match="tidak ada: "):
        nd.main(["--train", f, "--eval", str(tmp_path / "nope.jsonl")])
    out = tmp_path / "o.json"
    out.write_text("{}")
    with pytest.raises(SystemExit, match="sudah ada"):
        nd.main(["--train", f, "--eval", other, "--out", str(out)])
    with pytest.raises(SystemExit, match="max-ngrams"):
        nd.main(["--train", f, "--eval", other, "--max-ngrams", "5"])
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"text": "x"}\nnot json\n')
    with pytest.raises(SystemExit, match="JSON rusak"):
        nd.main(["--train", f, "--eval", str(bad)])
    with pytest.raises(SystemExit, match="--n"):
        nd.main(["--train", f, "--eval", other, "--n", "0"])


def test_max_pairs_caps_and_orders_pairs(tmp_path):
    evals = [doc("a"), " ".join(doc("b").split()[:30] + ["X"] + doc("b").split()[31:]), doc("c")]
    train = [doc("a"), doc("b"), doc("c")]
    r = run(tmp_path, train, evals, extra=("--max-pairs", "2"))
    assert len(r["top_pairs"]) == 2
    js = [p["jaccard"] for p in r["top_pairs"]]
    assert js == sorted(js, reverse=True) and js[0] == 1.0
    assert run(tmp_path.joinpath(), train, evals, extra=("--max-pairs", "0"))["top_pairs"] == []


def test_histogram_bins_cover_every_eval_document(tmp_path):
    words = doc("a", 120).split()
    variants = [" ".join(words[:k] + ["CH"] + words[k + 1:]) for k in (10, 40, 70)]
    train = [doc("a", 120)]
    r = run(tmp_path, train, variants + [doc("unrelated")])
    assert sum(r["best_jaccard_histogram"].values()) == r["eval_docs_compared"] == 4
