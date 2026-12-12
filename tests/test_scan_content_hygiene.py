"""Tes scan_content_hygiene.py. Data sintetis; hanya stdlib, tanpa jaringan. Tingkat: unit (data sintetis)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import scan_content_hygiene as sc  # noqa: E402

SECRET_HEX = "0123456789abcdef0123456789abcdef01234567"          # 40 heksadesimal
MD5 = "d41d8cd98f00b204e9800998ecf8427e"
SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
B64 = "QWxhZGRpbjpvcGVuIHNlc2FtZTEyMzQ1Njc4OTBhYmNkZWZnaGlqa2xt"
AWS = "AKIAIOSFODNN7EXAMPLE"
GH = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
SLACK = "xoxb-123456789012-abcdefghijkl"
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r"
SENTINEL = "ZZ-SENTINEL-TEKS-RAHASIA"


def write_dir(tmp_path, train, eval_, prefix="trackb_"):
    d = tmp_path / "data"
    d.mkdir()
    for split, docs in (("train", train), ("eval", eval_)):
        (d / f"{prefix}cyber_{split}.jsonl").write_text(
            "\n".join(json.dumps({"text": t}) for _, _, t in docs) + ("\n" if docs else ""), encoding="utf-8")
        (d / f"{prefix}cyber_meta_{split}.jsonl").write_text(
            "\n".join(json.dumps({"id": i, "kind": k}) for i, k, _ in docs) + ("\n" if docs else ""), encoding="utf-8")
    return d


def classes_of(text):
    return set(sc.scan_text(text))


@pytest.mark.parametrize("text,expected", [
    ("see https://example.com/x for details", "url"),
    ("write to someone@example.org now", "email_like"),
    ("connect to 10.1.2.3 first", "ipv4_like"),
    ("use <code>cmd</code> here", "code_tag"),
    ("remains (Citation: foo)", "residual_citation"),
    (f"hash {MD5} was seen", "hex_32"),
    (f"hash {SECRET_HEX} was seen", "hex_40"),
    (f"hash {SHA256} was seen", "hex_64"),
    (f"blob {'a1' * 18} end", "hex_other"),
    (f"blob {B64} end", "base64_like"),
    (f"key {AWS} end", "aws_access_key"),
    (f"token {GH} end", "github_token"),
    (f"token {SLACK} end", "slack_token"),
    ("-----BEGIN RSA PRIVATE KEY-----\nMIIB", "private_key_block"),
    (f"jwt {JWT} end", "jwt_like"),
    ("the password: hunter2hunter2 was set", "credential_assignment"),
    ("API_KEY=abcdef123456", "credential_assignment"),
])
def test_each_class_is_detected(text, expected):
    assert expected in classes_of(text)


@pytest.mark.parametrize("text", [
    "plain prose with no secret at all, just a sentence about passwords and tokens in general",
    "a hex-looking short value 0xdeadbeef and abcdef12 are short",
    "supercalifragilisticexpialidocious" * 2,                 # kata panjang tanpa angka dan huruf besar
    "AbCdEfGhIjKlMnOpQrStUvWxYzAbCdEfGhIjKlMnOpQrStUvWxYz",   # tanpa angka: bukan kandidat base64
    "the token is described in the specification",
    "version 1.2.3 and 10.0.0 are not addresses",
])
def test_no_false_positive_on_plain_text(text):
    got = classes_of(text)
    assert not (got - {"credential_assignment"}), got
    assert "credential_assignment" not in got


def test_hex_boundaries_and_length_buckets():
    assert "hex_32" in classes_of(MD5) and "hex_other" not in classes_of(MD5)
    assert classes_of("x" + MD5) == set()  # menempel pada huruf lain: bukan deretan heksadesimal
    assert classes_of(MD5[:31]) == set()
    assert "hex_other" in classes_of("a" * 33) and "hex_64" not in classes_of("a" * 33)
    assert "hex_64" in classes_of(SHA256) and "hex_32" not in classes_of(SHA256)


def test_scan_dir_counts_by_kind_and_split_and_ids(tmp_path):
    train = [("T1", "mitre", f"a {MD5} b"), ("T2", "mitre", "clean text"), ("CWE-1", "cwe", "see https://e.test/x")]
    eval_ = [("T3", "mitre", f"a {MD5} b {MD5}"), ("CWE-2", "cwe", "clean")]
    res = sc.scan_dir(write_dir(tmp_path, train, eval_), "trackb_")
    assert res["documents"] == {"cwe:eval": 1, "cwe:train": 1, "mitre:eval": 1, "mitre:train": 2}
    h = res["classes_with_hits"]
    assert h["hex_32"]["documents"] == 2 and h["hex_32"]["by_kind_split"] == {"mitre:eval": 1, "mitre:train": 1}
    assert [e["id"] for e in h["hex_32"]["examples"]] == ["T1", "T3"]
    assert h["url"]["documents"] == 1 and h["url"]["by_kind_split"] == {"cwe:train": 1}
    assert "base64_like" not in h and "hex_long" not in h


def test_sensitive_fragments_are_masked_but_url_and_ip_shown(tmp_path):
    train = [("T1", "mitre", f"k {AWS} and {SECRET_HEX} and a@b.cc and https://h.test/p and 10.0.0.1")]
    res = sc.scan_dir(write_dir(tmp_path, train, [("T2", "mitre", "x")]), "trackb_")
    dump = json.dumps(res)
    for secret in (AWS, SECRET_HEX, "a@b.cc"):
        assert secret not in dump
    assert "https://h.test/p" in dump and "10.0.0.1" in dump
    frag = res["classes_with_hits"]["aws_access_key"]["examples"][0]["fragments"][0]
    assert frag == f"AKIA...(len {len(AWS)})"


def test_limits_on_examples_and_fragments(tmp_path):
    train = [(f"T{i}", "mitre", " ".join(f"https://h{k}.test/" for k in range(6))) for i in range(40)]
    res = sc.scan_dir(write_dir(tmp_path, train, [("E", "mitre", "x")]), "trackb_")
    u = res["classes_with_hits"]["url"]
    assert u["documents"] == 40 and len(u["examples"]) == 15
    assert all(len(e["fragments"]) == 3 for e in u["examples"])


def test_main_prints_json_never_document_text_and_writes_out(tmp_path, capsys):
    d = write_dir(tmp_path, [("T1", "mitre", f"{SENTINEL} {B64}")], [("T2", "mitre", "x")])
    out = tmp_path / "res.json"
    assert sc.main(["--dir", str(d), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert SENTINEL not in printed and B64 not in printed
    assert json.loads(printed) == json.loads(out.read_text(encoding="utf-8"))
    assert "base64_like" in json.loads(printed)["classes_with_hits"]


def test_main_refuses_to_overwrite_out_and_leaves_it(tmp_path, capsys):
    d = write_dir(tmp_path, [("T1", "mitre", "x")], [("T2", "mitre", "y")])
    out = tmp_path / "res.json"
    out.write_text("MILIK PEMILIK", encoding="utf-8")
    assert sc.main(["--dir", str(d), "--out", str(out)]) == 2
    assert out.read_text(encoding="utf-8") == "MILIK PEMILIK"
    assert "sudah ada" in capsys.readouterr().err


def test_bad_inputs_exit_2(tmp_path, capsys):
    assert sc.main(["--dir", str(tmp_path / "nope")]) == 2
    assert "tidak ada" in capsys.readouterr().err
    d = write_dir(tmp_path, [("T1", "mitre", "x")], [("T2", "mitre", "y")])
    (d / "trackb_cyber_meta_eval.jsonl").write_text("", encoding="utf-8")
    assert sc.main(["--dir", str(d)]) == 2
    assert "sidecar" in capsys.readouterr().err
    (d / "trackb_cyber_eval.jsonl").write_text('{"teks": "x"}\n', encoding="utf-8")
    (d / "trackb_cyber_meta_eval.jsonl").write_text('{"id": "T2", "kind": "mitre"}\n', encoding="utf-8")
    assert sc.main(["--dir", str(d)]) == 2
    assert "field 'text'" in capsys.readouterr().err
    (d / "trackb_cyber_eval.jsonl").write_text("{rusak\n", encoding="utf-8")
    assert sc.main(["--dir", str(d)]) == 2
    assert "baris 1" in capsys.readouterr().err


def test_custom_prefix_and_output_is_deterministic(tmp_path):
    d = write_dir(tmp_path, [("T1", "mitre", f"{MD5}")], [("T2", "mitre", "x")], prefix="alt_")
    a = sc.scan_dir(d, "alt_")
    b = sc.scan_dir(d, "alt_")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    with pytest.raises(FileNotFoundError):
        sc.scan_dir(d, "trackb_")


def test_never_modifies_inputs(tmp_path):
    d = write_dir(tmp_path, [("T1", "mitre", f"{MD5}")], [("T2", "mitre", "x")])
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    sc.scan_dir(d, "trackb_")
    assert before == {p.name: p.read_bytes() for p in d.iterdir()}


@pytest.mark.parametrize("text", [
    "key ASIAIOSFODNN7EXAMPLE end", f"t {SLACK.replace('xoxb', 'xoxp')}", f"t {SLACK.replace('xoxb', 'xoxs')}",
    f"t {SLACK.replace('xoxb', 'xoxa')}", f"t {SLACK.replace('xoxb', 'xoxr')}"])
def test_all_documented_prefixes_of_known_tokens_are_detected(text):
    assert classes_of(text) & {"aws_access_key", "slack_token"}


def test_credential_assignment_needs_a_value_of_at_least_six_characters():
    assert "credential_assignment" in classes_of("password: abcdef")
    assert "credential_assignment" not in classes_of("password: abcde")
    assert "credential_assignment" not in classes_of("password is required")


def test_long_fragments_are_truncated_to_80_characters(tmp_path):
    url = "https://h.test/" + "p" * 200
    res = sc.scan_dir(write_dir(tmp_path, [("T1", "mitre", url)], [("T2", "mitre", "x")]), "trackb_")
    frag = res["classes_with_hits"]["url"]["examples"][0]["fragments"][0]
    assert len(frag) == 80 and frag == url[:80]


def test_base64_like_length_boundary_and_character_mix():
    ok40 = "Ab1" + "x" * 37
    assert len(ok40) == 40 and "base64_like" in classes_of(f"v {ok40} end")
    assert "base64_like" not in classes_of(f"v {ok40[:-1]} end")  # 39
    assert "base64_like" not in classes_of("v " + "ab1" * 14 + " end")  # tanpa huruf besar
    assert "base64_like" not in classes_of("v " + "AB1" * 14 + " end")  # tanpa huruf kecil
    assert "base64_like" not in classes_of("v " + "Abc" * 14 + " end")  # tanpa angka


# ---------------------------------------------------------------- DA-10: cabang pelindung regex bergrup
def test_scan_text_reports_whole_match_for_regex_with_capture_groups(monkeypatch):
    # Semua CLASSES saat ini tanpa grup tangkap; cabang ini menjaga agar regex bergrup di masa depan
    # tetap melaporkan kecocokan penuh, bukan isi grup (perilaku findall).
    import re
    monkeypatch.setitem(sc.CLASSES, "url", re.compile(r"(https?)://(\S+)"))
    assert sc.scan_text("see https://a.test/x now")["url"] == ["https://a.test/x"]
    monkeypatch.setitem(sc.CLASSES, "url", re.compile(r"https?://\S+"))
    assert sc.scan_text("see https://a.test/x now")["url"] == ["https://a.test/x"]
    monkeypatch.setitem(sc.CLASSES, "url", re.compile(r"https?://(\S+)"))
    assert sc.scan_text("see https://a.test/x now")["url"] == ["https://a.test/x"]
