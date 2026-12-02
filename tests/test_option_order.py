"""Tes check_option_order. Data sintetis; tanpa torch, tanpa jaringan."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_option_order as co  # noqa: E402

LET = "ABCD"


def opts(*texts):
    return dict(zip(LET, texts))


def test_first_numbers_desimal_koma_ribuan_minus_dan_opsi_tanpa_angka():
    assert co.first_numbers(opts("CVE-2021-1", "about 1,024 bytes", "3.5 GB", "7")) == [2021.0, 1024.0, 3.5, 7.0]
    assert co.first_numbers(opts("1", "2", "HTTP", "4")) is None


@pytest.mark.parametrize("texts,expected", [
    (("80", "443", "8080", "9000"), {"numeric_monotonic"}),
    (("2,048", "1,024", "512", "256"), {"numeric_monotonic"}),              # menurun, koma ribuan
    (("80", "22", "443", "8080"), set()),                                   # tidak monoton
    (("1", "1", "2", "3"), set()),                                          # seri: tidak ketat
    (("80", "443", "HTTP", "8080"), set()),                                 # satu opsi tanpa angka
    (("Port 80 and 443", "Port 100 and 1", "Port 200", "Port 300 only"), {"numeric_monotonic"}),  # angka pertama
    (("T1003", "T1059", "T1110", "T1566"), {"numeric_monotonic", "alpha_sorted"}),
    (("Apple", "banana", "Cherry", "date"), {"alpha_sorted"}),              # tanpa membedakan huruf besar/kecil
    (("delta", "charlie", "bravo", "alpha"), set()),                        # abjad menurun tidak diperiksa
    (("same", "same", "zebra", "zulu"), set()),                             # teks sama: tidak ketat
    (("5", "1", "9", "3"), set()),
])
def test_classify_item(texts, expected):
    assert co.classify_item({"options": opts(*texts)}) == expected


def mk(q, texts):
    return {"id": q, "question": q, "options": opts(*texts), "answer": "A"}


ITEMS = [mk("q1", ["80", "443", "8080", "9000"]), mk("q2", ["xx", "yy", "zz", "ww"]),
         mk("q3", ["apple", "banana", "cherry", "date"]), mk("q4", ["5", "1", "9", "3"])]


def key(q):
    return hashlib.sha256(q.encode("utf-8")).hexdigest()[:16]


def test_flag_items_order_kunci_dan_kategori():
    f = co.flag_items_order(ITEMS)
    assert f == {key("q1"): {"numeric_monotonic"}, key("q3"): {"alpha_sorted"}}


def write_tsv(path, items):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["Question", "Option A", "Option B", "Option C", "Option D", "GT"])
        for it in items:
            w.writerow([it["question"]] + [it["options"][L] for L in LET] + [it["answer"]])


def test_main_ujung_ke_ujung(tmp_path, capsys):
    tsv, out, res = tmp_path / "b.tsv", tmp_path / "o.json", tmp_path / "r.json"
    write_tsv(tsv, ITEMS)
    sha = hashlib.sha256(tsv.read_bytes()).hexdigest()
    rows = [("q1", ["A", "B"]), ("q2", ["A", "A"]), ("q3", ["A", "B"]), ("q4", ["B", "B"])]
    br = {"rotations": 2, "file_sha256": sha,
          "items": [{"k": key(q), "gold": "A", "pred": p[0], "preds": p} for q, p in rows]}
    res.write_text(json.dumps({"benchmarks": {"t": br}}))
    rep = co.main(["--bench", f"t={tsv}", "--result", str(res), "--bootstrap", "0", "--out", str(out)])
    r = rep["benchmarks"]["t"]
    assert r["flagged_items"] == 2 and r["categories"] == {"numeric_monotonic": 1, "alpha_sorted": 1}
    assert r["numeric_parseable"] == 2                      # q1 dan q4 (q4 berangka tetapi tidak monoton)
    assert r["rotation"]["all"]["accuracy_by_rotation"] == [0.75, 0.25]
    assert r["rotation"]["with_refs"]["accuracy_by_rotation"] == [1.0, 0.0]
    assert r["rotation"]["without_refs"]["accuracy_by_rotation"] == [0.5, 0.5]
    assert json.loads(out.read_text())["benchmarks"]["t"]["file_sha256"] == sha
    o = capsys.readouterr().out
    assert "== t:" in o and "semua-opsi-berangka=2" in o and "apple" not in o and "443" not in o
    # tanpa --result: hanya hitungan
    rep2 = co.main(["--bench", f"t={tsv}"])
    assert "rotation" not in rep2["benchmarks"]["t"] and rep2["benchmarks"]["t"]["flagged_items"] == 2
    with pytest.raises(SystemExit, match="sudah ada"):
        co.main(["--bench", f"t={tsv}", "--out", str(out)])
    res.write_text(json.dumps({"benchmarks": {"t": {**br, "file_sha256": "deadbeef"}}}))
    with pytest.raises(SystemExit, match="sha256"):
        co.main(["--bench", f"t={tsv}", "--result", str(res)])
    with pytest.raises(SystemExit, match="tidak ada di hasil"):
        co.main(["--bench", f"nope={tsv}", "--result", str(res)])
    jl = tmp_path / "b.jsonl"
    jl.write_text("")
    with pytest.raises(SystemExit, match="hanya .tsv/.json"):
        co.main(["--bench", f"t={jl}"])


def test_numeric_parseable_difiere_dari_soal_bertanda(tmp_path):
    items = [mk("n1", ["1", "2", "3", "4"]), mk("n2", ["4", "1", "3", "2"]), mk("n3", ["9", "5", "7", "6"]),
             mk("n4", ["aa", "bb", "cc", "dd"])]
    tsv = tmp_path / "c.tsv"
    write_tsv(tsv, items)
    r = co.main(["--bench", f"c={tsv}"])["benchmarks"]["c"]
    assert r["flagged_items"] == 2 and r["numeric_parseable"] == 3     # n1 (naik) dan n4 (abjad); n2,n3 berangka acak
    # n1 juga terurut abjad sebagai teks ("1" < "2" < "3" < "4"), jadi satu soal bisa masuk dua kategori
    assert r["categories"] == {"numeric_monotonic": 1, "alpha_sorted": 2}
