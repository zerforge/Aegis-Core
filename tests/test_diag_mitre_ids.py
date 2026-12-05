"""Tes diag_mitre_ids.py. Data sintetis; hanya stdlib, tanpa jaringan. Tingkat: unit (data sintetis)."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import clean_cyber_data as cc  # noqa: E402
import diag_mitre_ids as dm  # noqa: E402

LONG = "Adversaries may do a demo thing with enough words to pass the length filter. " * 3
SENTINEL = "ZZ-SENTINEL-DESKRIPSI-RAHASIA"


def ref(ident, source="mitre-attack"):
    return {"source_name": source, "external_id": ident, "url": "https://example.test/x"}


def obj(typ, name, ident, desc=LONG, refs=None, **extra):
    o = {"type": typ, "name": name, "description": desc,
         "external_references": refs if refs is not None else ([ref(ident)] if ident else [])}
    o.update(extra)
    return o


def bundle(objects, **extra):
    b = {"type": "bundle", "id": "bundle--demo", "spec_version": "2.0", "objects": objects}
    b.update(extra)
    return b


def write(tmp_path, b, name="b.json"):
    p = tmp_path / name
    p.write_text(json.dumps(b), encoding="utf-8")
    return p


def test_kept_set_equals_process_mitre_exactly(tmp_path, monkeypatch):
    objs = [
        obj("attack-pattern", "Keep A", "T1001"),
        obj("intrusion-set", "Keep B", "G0001"),
        obj("malware", "Revoked", "S0001", revoked=True),
        obj("tool", "Deprecated", "S0002", x_mitre_deprecated=True),
        obj("campaign", "Empty desc", "C0001", desc=""),
        obj("course-of-action", "Short", "M1001", desc="tiny"),
        obj("identity", "Wrong type", "X0001"),
        obj("attack-pattern", "Cite only", "T1002", desc="(Citation: Foo) " * 3),
        obj("attack-pattern", "Border", "T1003", desc="x" * (101 - len("Title: Border\nDescription: "))),
        obj("attack-pattern", "Exact100", "T1004", desc="x" * (100 - len("Title: Exact100\nDescription: "))),
    ]
    p = write(tmp_path, bundle(objs))
    monkeypatch.setattr(cc, "INPUT_MITRE", p)
    expected = [d["text"] for d in cc.process_mitre()]
    kept, excluded = dm.select_objects(dm.load_bundle(p))
    assert [t for _, t in kept] == expected
    assert [o["name"] for o, _ in kept] == ["Keep A", "Keep B", "Border"]
    assert excluded == {"revoked": 1, "deprecated": 1, "no_description": 1, "text_too_short": 3,
                        "type_not_used": 1}


def test_non_dict_entries_are_counted_not_crashing():
    # clean_cyber_data.process_mitre would raise AttributeError here; the diagnostic must report instead
    kept, excluded = dm.select_objects(bundle([obj("attack-pattern", "A", "T1001"), "x", 5, None]))
    assert len(kept) == 1 and excluded == {"not_an_object": 3}
    r = dm.analyse(bundle([obj("attack-pattern", "A", "T1001"), "x"]))
    assert r["bundle"]["object_types"] == {"(not an object)": 1, "attack-pattern": 1}


def test_id_states_per_type_and_prefixes():
    objs = [
        obj("attack-pattern", "One", "T1001"),
        obj("attack-pattern", "Sub", "T1001.001"),
        obj("attack-pattern", "None", None),
        obj("attack-pattern", "Several", None, refs=[ref("T1005"), ref("T1006")]),
        obj("attack-pattern", "Bad shape", "T10"),
        obj("intrusion-set", "Group", "G0002"),
    ]
    r = dm.analyse(bundle(objs))
    ap = r["per_type"]["attack-pattern"]
    assert ap["kept"] == 5
    assert ap["exactly_one_attack_id"] == 3
    assert ap["no_attack_id"] == 1
    assert ap["several_attack_ids"] == 1
    assert ap["id_shape_violations"] == 1
    assert ap["prefix_letters"] == {"T": 2}
    assert r["per_type"]["intrusion-set"]["prefix_letters"] == {"G": 1}
    assert r["id_summary"]["kept_with_exactly_one_attack_id"] == 4
    assert r["id_summary"]["kept_without_exactly_one_attack_id"] == 2


def test_duplicate_ids_and_title_collisions():
    objs = [obj("attack-pattern", "A", "T1001"), obj("tool", "B", "T1001"),
            obj("attack-pattern", "C", "T1002")]
    s = dm.analyse(bundle(objs))["id_summary"]
    assert s["duplicate_ids"] == 1 and s["duplicate_id_examples"] == ["T1001"]
    assert s["titles_checked"] == 3 and s["distinct_id_titles"] == 3
    same = [obj("attack-pattern", "Same", "T1001"), obj("tool", "Same", "T1001")]
    s2 = dm.analyse(bundle(same))["id_summary"]
    assert s2["titles_checked"] == 2 and s2["distinct_id_titles"] == 1


def test_shared_names_counts_names_and_objects():
    objs = [obj("attack-pattern", "Code Signing", "T1553.002"),
            obj("course-of-action", "Code Signing", "M1045"),
            obj("malware", "Solo", "S0003"),
            obj("attack-pattern", "Tri", "T2001"), obj("attack-pattern", "Tri", "T2002"),
            obj("tool", "Tri", "S0010")]
    assert dm.analyse(bundle(objs))["shared_names"] == {"names": 2, "objects": 5}


def test_id_like_values_from_other_sources_are_reported_not_counted_as_attack_ids():
    o = obj("attack-pattern", "Other", None, refs=[ref("T1001", source="other-source")])
    r = dm.analyse(bundle([o]))
    assert r["per_type"]["attack-pattern"]["no_attack_id"] == 1
    assert r["id_summary"]["id_like_values_from_other_sources"] == {"other-source": 1}


def test_hygiene_counts_documents_not_occurrences():
    d = ("See [link](https://x.test/a) and [two](https://x.test/b) <code>net user</code> "
         "mail a.b@ex.org ip 10.0.0.1 and (Citation: leftover) " + LONG)
    objs = [obj("attack-pattern", "H", "T1001", desc=d), obj("attack-pattern", "Plain", "T1002")]
    h = dm.analyse(bundle(objs))["content_hygiene_documents_with"]
    # "(Citation: leftover)" dihapus oleh clean_text, jadi tidak tersisa; dokumen "Plain" tidak memuat apa pun.
    assert h == {"markdown_link": 1, "url": 1, "residual_citation": 0, "code_tag": 1,
                 "email_like": 1, "ipv4_like": 1}


def test_residual_citation_detected_when_cleaner_cannot_strip_it():
    # clean_text hanya menghapus "(Citation:" dengan titik dua; bentuk tanpa titik dua tetap tinggal
    d = "Text (Citation without colon) " + LONG
    h = dm.analyse(bundle([obj("attack-pattern", "R", "T1001", desc=d)]))["content_hygiene_documents_with"]
    assert h["residual_citation"] == 1


def test_bundle_report_whitelisted_short_values_only():
    long_name = "N" * 200
    coll = {"type": "x-mitre-collection", "name": "Enterprise ATT&CK", "x_mitre_version": "18.1",
            "description": SENTINEL, "modified": long_name, "secret": "no"}
    b = bundle([coll, obj("attack-pattern", "A", "T1001", x_mitre_attack_spec_version="3.2.0")])
    r = dm.analyse(b)
    assert r["bundle"]["collection_objects"] == [{"type": "x-mitre-collection", "name": "Enterprise ATT&CK",
                                                   "x_mitre_version": "18.1"}]
    assert r["bundle"]["type"] == "bundle" and r["bundle"]["spec_version"] == "2.0"
    assert r["bundle"]["x_mitre_attack_spec_version_of_kept"] == {"3.2.0": 1}
    assert r["bundle"]["object_types"] == {"attack-pattern": 1, "x-mitre-collection": 1}
    assert SENTINEL not in json.dumps(r) and "secret" not in json.dumps(r)


def test_cli_prints_report_without_description_text_and_does_not_touch_input(tmp_path, capsys):
    objs = [obj("attack-pattern", "A", "T1001", desc=LONG + SENTINEL)]
    p = write(tmp_path, bundle(objs))
    before = (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns, sorted(x.name for x in tmp_path.iterdir()))
    assert dm.main(["--input", str(p)]) == 0
    out = capsys.readouterr().out
    rep = json.loads(out)
    assert SENTINEL not in out
    assert rep["input"]["sha256"] == before[0] and rep["input"]["bytes"] == p.stat().st_size
    assert rep["selection"]["kept"] == 1 and rep["tool_version"] == dm.__version__
    after = (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns, sorted(x.name for x in tmp_path.iterdir()))
    assert after == before


def test_cli_errors_exit_2(tmp_path, capsys):
    assert dm.main(["--input", str(tmp_path / "missing.json")]) == 2
    assert "tidak ada" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert dm.main(["--input", str(bad)]) == 2
    arr = tmp_path / "arr.json"
    arr.write_text("[]", encoding="utf-8")
    assert dm.main(["--input", str(arr)]) == 2
    nolist = tmp_path / "nolist.json"
    nolist.write_text(json.dumps({"objects": {}}), encoding="utf-8")
    assert dm.main(["--input", str(nolist)]) == 2
    assert capsys.readouterr().err.count("GALAT:") == 3


def test_empty_bundle_is_valid_and_reports_zero(tmp_path):
    r = dm.analyse(bundle([]))
    assert r["selection"]["kept"] == 0 and r["per_type"] == {}
    assert r["id_summary"]["titles_checked"] == 0 and r["shared_names"] == {"names": 0, "objects": 0}


def test_malformed_references_are_ignored_not_crashing():
    refs = [ref("T1001"), "text", None, {"source_name": "mitre-attack", "external_id": 1234},
            {"source_name": "mitre-attack"}]
    o1 = obj("attack-pattern", "Mixed", None, refs=refs)
    o2 = obj("attack-pattern", "Not a list", None, refs="oops")
    o3 = {"type": "tool", "name": "No refs key", "description": LONG}
    r = dm.analyse(bundle([o1, o2, o3]))
    assert r["per_type"]["attack-pattern"]["exactly_one_attack_id"] == 1
    assert r["per_type"]["attack-pattern"]["no_attack_id"] == 1
    assert r["per_type"]["tool"]["no_attack_id"] == 1
    assert r["id_summary"]["kept_with_exactly_one_attack_id"] == 1
