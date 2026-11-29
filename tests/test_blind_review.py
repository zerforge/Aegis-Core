"""Tes make_blind_review dan score_blind_review dengan data sintetis."""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_blind_review as mk  # noqa: E402
import score_blind_review as sc  # noqa: E402


def gen(model, tag, n=20, **over):
    d = {"model_id": model, "revision_arg": "r" + tag, "commit_hash": "h" + tag,
         "prompts_sha256": "p", "decoding": {"do_sample": False, "max_new_tokens": 100}, "dtype": "fp16",
         "outputs": [{"id": f"gen-{i:03d}", "prompt": f"prompt {i}", "text": f"teks-{tag}-{i}\n```\nx",
                      "new_tokens": 10, "hit_eos": i % 2 == 0,
                      "metrics": {"cjk_ratio": 0.0, "id_stopword_share": 0.5, "distinct_3gram_ratio": 1.0}}
                     for i in range(n)]}
    d.update(over)
    return d


def write(tmp, name, d):
    p = tmp / name
    p.write_text(json.dumps(d), encoding="utf-8")
    return str(p)


def test_flips_exactly_half_deterministic_and_seed_dependent():
    ids = [f"gen-{i:03d}" for i in range(20)]
    f1, f2, f3 = mk.assign_flips(ids, 7), mk.assign_flips(ids, 7), mk.assign_flips(ids, 8)
    assert f1 == f2 and f1 != f3
    assert sum(f1.values()) == 10
    assert sum(mk.assign_flips(ids[:5], 1).values()) == 2


def test_pair_checks():
    a, b = gen("m1", "a"), gen("m2", "b")
    mk.check_pair(a, b)
    with pytest.raises(ValueError, match="sama"):
        mk.check_pair(a, gen("m1", "a"))
    with pytest.raises(ValueError, match="prompts_sha256"):
        mk.check_pair(a, gen("m2", "b", prompts_sha256="q"))
    with pytest.raises(ValueError, match="decoding"):
        mk.check_pair(a, gen("m2", "b", decoding={"do_sample": True}))
    c = gen("m2", "b")
    c["outputs"][3]["prompt"] = "lain"
    with pytest.raises(ValueError, match="prompt"):
        mk.check_pair(a, c)


def test_fence_handles_backticks():
    assert mk.fence("a").startswith("```\n")
    assert mk.fence("x ``` y").startswith("````\n")


def make(tmp, seed=3, model_b="m2"):
    out = tmp / "out"
    mk.main(["--a", write(tmp, "a.json", gen("m1", "a")), "--b", write(tmp, "b.json", gen(model_b, "b")),
             "--seed", str(seed), "--out-dir", str(out)])
    return out


def test_make_outputs_blind_and_key_consistent(tmp_path, capsys):
    out = make(tmp_path)
    printed = capsys.readouterr().out
    assert "m1" not in printed and "m2" not in printed
    sheet = (out / "review_sheet.md").read_text(encoding="utf-8")
    assert "m1" not in sheet and "m2" not in sheet and "revisi" not in sheet.lower()
    key = json.loads((out / "blind_key.json").read_text(encoding="utf-8"))
    assert len(key["x_is"]) == 20 and sum(v == "b" for v in key["x_is"].values()) == 10
    # kunci cocok dengan isi lembar: teks X untuk gen-000 berasal dari model yang dicatat kunci
    sec = sheet.split("## gen-000")[1].split("## gen-001")[0]
    x_text = sec.split("**Teks X:**")[1].split("**Teks Y:**")[0]
    assert f"teks-{key['x_is']['gen-000']}-0" in x_text
    rows = list(csv.reader(open(out / "scores_template.csv", encoding="utf-8")))
    assert rows[0] == list(mk.CSV_COLUMNS) and len(rows) == 41
    assert key["heuristics"]["a"]["hit_eos"] == 10


def test_make_is_reproducible_and_refuses_overwrite(tmp_path):
    out = make(tmp_path)
    k1 = (out / "blind_key.json").read_bytes()
    with pytest.raises(SystemExit):
        make(tmp_path)
    t2 = tmp_path / "second"
    t2.mkdir()
    out2 = make(t2)
    assert (out2 / "blind_key.json").read_bytes() == k1


def test_leak_check(tmp_path):
    a = gen("secretmodel", "a")
    a["outputs"][0]["text"] = "ini dari SecretModel"
    with pytest.raises(ValueError, match="nama model"):
        mk.build(a, gen("m2", "b"), 1, {"a": "x", "b": "y"})


def test_sign_test_known_values():
    assert sc.sign_test_p(8, 2) == pytest.approx(0.109375)
    assert sc.sign_test_p(10, 0) == pytest.approx(2 / 1024)
    assert sc.sign_test_p(5, 5) == 1.0
    assert sc.sign_test_p(0, 0) == 1.0
    assert sc.sign_test_p(2, 8) == sc.sign_test_p(8, 2)


def fill(out, fn):
    p = out / "scores_template.csv"
    rows = list(csv.reader(open(p, encoding="utf-8")))
    for r in rows[1:]:
        r[2:5] = [str(v) for v in fn(r[0], r[1])]
    w = out / "scores.csv"
    csv.writer(open(w, "w", newline="", encoding="utf-8")).writerows(rows)
    return w


def test_score_unblinds_correctly(tmp_path, capsys):
    out = make(tmp_path)
    key = json.loads((out / "blind_key.json").read_text(encoding="utf-8"))

    def fn(pid, which):  # model 'a' selalu 4, model 'b' selalu 2
        m = key["x_is"][pid] if which == "X" else ("b" if key["x_is"][pid] == "a" else "a")
        return (4, 4, 4) if m == "a" else (2, 2, 2)
    w = fill(out, fn)
    res = sc.analyze(key, sc.load_scores(w, set(key["x_is"])))
    for c in sc.CRITERIA:
        v = res["criteria"][c]
        assert v["mean"] == {"a": 4.0, "b": 2.0} and v["a_wins"] == 20 and v["b_wins"] == 0
    assert res["criteria"]["total"]["mean"] == {"a": 12.0, "b": 6.0}
    sc.main(["--key", str(out / "blind_key.json"), "--scores", str(w)])
    assert "m1" in capsys.readouterr().out


def test_score_rejects_bad_input(tmp_path):
    out = make(tmp_path)
    ids = set(json.loads((out / "blind_key.json").read_text(encoding="utf-8"))["x_is"])
    with pytest.raises(ValueError, match="1-5"):  # templat kosong
        sc.load_scores(out / "scores_template.csv", ids)
    for bad in (0, 6):
        w = fill(out, lambda p, k: (3, 3, bad))
        with pytest.raises(ValueError, match="1-5"):
            sc.load_scores(w, ids)
    w = fill(out, lambda p, k: (3, 3, 3))
    rows = list(csv.reader(open(w, encoding="utf-8")))
    short = out / "short.csv"
    csv.writer(open(short, "w", newline="", encoding="utf-8")).writerows(rows[:-1])
    with pytest.raises(ValueError, match="belum ada"):
        sc.load_scores(short, ids)
    dup = out / "dup.csv"
    csv.writer(open(dup, "w", newline="", encoding="utf-8")).writerows(rows + [rows[-1]])
    with pytest.raises(ValueError, match="duplikat"):
        sc.load_scores(dup, ids)
    badh = out / "badh.csv"
    csv.writer(open(badh, "w", newline="", encoding="utf-8")).writerows([["id"]] + rows[1:])
    with pytest.raises(ValueError, match="kolom"):
        sc.load_scores(badh, ids)
