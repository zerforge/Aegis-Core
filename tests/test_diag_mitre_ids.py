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


# ---- v0.2.0: anatomi tautan -----------------------------------------------------------------------
LINKS_DOC = (
    "Intro [T1055](https://attack.mitre.org/techniques/T1055) and "
    "[Foo](https://attack.mitre.org/software/S0001) plus [Ext](https://example.org/a/b?x=1) "
    "rel [R](/techniques/T1) mail [M](mailto:a@b.c) empty []() "
    "wiki [W](https://en.wikipedia.org/wiki/X_(Y)) "
    "urltext [https://u.test/p](https://u.test/p) "
    'spaced [S](https://s.test/q "title") plain https://plain.test/z here. ' + LONG)


def test_link_anatomy_counts_on_a_known_document():
    la = dm.analyse(bundle([obj("attack-pattern", "L", "T1001", desc=LINKS_DOC),
                            obj("attack-pattern", "Plain", "T1002")]))["link_anatomy"]
    assert la["documents"] == 2 and la["documents_with_links"] == 1 and la["links_total"] == 8
    assert la["links_per_document"] == {"min": 0, "median": 0, "p95": 0, "max": 8}
    assert la["hosts"]["items"] == {"attack.mitre.org": 2, "example.org": 1, "(no scheme)": 1,
                                    "(scheme:mailto)": 1, "en.wikipedia.org": 1, "u.test": 1, "s.test": 1}
    assert la["hosts"]["distinct"] == 7 and la["hosts"]["beyond_top"] == 0
    assert la["paths"]["items"] == {"attack.mitre.org/techniques": 1, "attack.mitre.org/software": 1,
                                    "example.org/a": 1, "en.wikipedia.org/wiki": 1, "u.test/p": 1,
                                    "s.test/q": 1}
    assert la["link_text"] == {"is_url": 1, "is_id_shape": 1, "empty_text_links": 1}
    assert la["link_target"] == {"with_whitespace": 1, "with_open_paren": 1}
    assert la["syntax"] == {"open_sequences_total": 9, "matched_links": 8, "unmatched_open_sequences": 1}
    assert la["plain_urls_outside_links"]["documents"] == 1
    assert la["plain_urls_outside_links"]["hosts"]["items"] == {"plain.test": 1}
    b = la["strip_targets_policy_B"]
    assert b["documents_changed"] == 1
    assert b["documents_with_link_syntax_left"] == 1  # the empty "[]()" stays
    assert b["documents_with_url_left"] == 1          # link text that is a URL and the plain URL stay


def test_link_count_distribution_and_buckets():
    counts = [0, 1, 2, 4, 12]
    objs = [obj("attack-pattern", f"D{i}", f"T{1000 + i}",
                desc=LONG + " ".join(f"[a](https://h{j}.test/x)" for j in range(c)))
            for i, c in enumerate(counts)]
    la = dm.analyse(bundle(objs))["link_anatomy"]
    assert la["links_per_document"] == {"min": 0, "median": 2, "p95": 4, "max": 12}
    assert la["documents_by_link_count"] == {"0": 1, "1": 1, "2": 1, "3-5": 1, "6-10": 0, "11+": 1}
    assert la["links_total"] == sum(counts) and la["documents_with_links"] == 4


def test_strip_policy_measures_exact_character_counts():
    desc = "x" * 100 + " [ab](https://q.test/ccc)"
    la = dm.analyse(bundle([obj("attack-pattern", "N", "T1001", desc=desc)]))["link_anatomy"]
    b = la["strip_targets_policy_B"]
    assert (b["chars_total"], b["chars_removed"], b["share_removed_percent"]) == (147, 22, 14.97)
    assert b["documents_with_link_syntax_left"] == 0 and b["documents_with_url_left"] == 0


def test_strip_link_targets_keeps_text_and_is_idempotent():
    assert dm.strip_link_targets("a [b](http://x.y/z) c") == "a b c"
    assert dm.strip_link_targets("[a](u) [](v)") == "a [](v)"
    once = dm.strip_link_targets(LINKS_DOC)
    assert dm.strip_link_targets(once) == once
    assert "attack.mitre.org" not in once and "[T1055]" not in once and "T1055" in once


@pytest.mark.parametrize("target,expected", [
    ("https://a_b.test/x", ("(odd host)", "x")),
    ("https://ev\x1bil.test/x", ("(odd host)", "x")),
    ("https://ok.test/weird%20seg/x", ("ok.test", "(other)")),
    ("https://root.test/", ("root.test", "(root)")),
    ("https://root2.test", ("root2.test", "(root)")),
    ("HTTPS://UP.TEST/Abc", ("up.test", "Abc")),
    ("http://[::1", ("(unparseable)", None)),
    ("ftp://f.test/x", ("(scheme:ftp)", None)),
    ("mailto:a@b.c", ("(scheme:mailto)", None)),
    ("/relative/path", ("(no scheme)", None)),
    ("   ", ("(no scheme)", None)),
    ('https://s.test/q "title"', ("s.test", "q")),
])
def test_classify_target(target, expected):
    assert dm.classify_target(target) == expected


def test_top_counts_limits_items_and_reports_the_rest():
    c = dm.Counter({f"h{i}": i + 1 for i in range(25)})
    t = dm.top_counts(c)
    assert len(t["items"]) == 20 and t["distinct"] == 25 and t["beyond_top"] == 15
    assert min(t["items"].values()) == 6 and max(t["items"].values()) == 25


def test_link_anatomy_output_has_no_link_text_or_description_text(tmp_path, capsys):
    desc = f"{LONG} [SENTINEL_LABEL](https://safe.test/p) {SENTINEL}"
    p = write(tmp_path, bundle([obj("attack-pattern", "A", "T1001", desc=desc)]))
    assert dm.main(["--input", str(p)]) == 0
    out = capsys.readouterr().out
    assert "SENTINEL_LABEL" not in out and SENTINEL not in out
    assert json.loads(out)["link_anatomy"]["hosts"]["items"] == {"safe.test": 1}


def test_link_anatomy_on_empty_input_is_zeroed():
    la = dm.link_anatomy([])
    assert la["documents"] == 0 and la["links_total"] == 0
    assert la["links_per_document"] == {"min": 0, "median": 0, "p95": 0, "max": 0}
    assert la["strip_targets_policy_B"]["share_removed_percent"] == 0.0


def test_label_and_target_edge_cases():
    desc = (LONG + " [ HTTP://U.TEST/L ](http://plain-http.test/p) [ T1055 ](https://t.test/p ) "
            "[Z](https://z.test/q) outside http://outside.test/o and https://outside2.test/o2 end")
    la = dm.analyse(bundle([obj("attack-pattern", "E", "T1001", desc=desc)]))["link_anatomy"]
    assert la["plain_urls_outside_links"]["hosts"]["items"] == {"outside.test": 1, "outside2.test": 1}
    assert la["links_total"] == 3
    assert la["hosts"]["items"] == {"plain-http.test": 1, "t.test": 1, "z.test": 1}
    assert la["paths"]["items"] == {"plain-http.test/p": 1, "t.test/p": 1, "z.test/q": 1}
    assert la["link_text"]["is_url"] == 1 and la["link_text"]["is_id_shape"] == 1
    assert la["link_target"] == {"with_whitespace": 0, "with_open_paren": 0}


def test_p95_and_median_on_twenty_one_documents():
    objs = [obj("attack-pattern", f"D{i}", f"T{1000 + i}",
                desc=LONG + " ".join("[a](https://h.test/x)" for _ in range(i))) for i in range(21)]
    la = dm.analyse(bundle(objs))["link_anatomy"]
    assert la["links_per_document"] == {"min": 0, "median": 10, "p95": 19, "max": 20}


# ---------------------------------------------------------------- DA-10: celah dari mutation run
def test_link_count_bucket_boundaries_are_inclusive_on_both_ends():
    counts = [3, 5, 6, 10, 11]
    objs = [obj("attack-pattern", f"B{i}", f"T{1000 + i}",
                desc=LONG + " ".join(f"[a](https://h{j}.test/x)" for j in range(c)))
            for i, c in enumerate(counts)]
    la = dm.analyse(bundle(objs))["link_anatomy"]
    assert la["documents_by_link_count"] == {"0": 0, "1": 0, "2": 0, "3-5": 2, "6-10": 2, "11+": 1}
    exact = [(c, dm.analyse(bundle([obj("attack-pattern", "E", "T1001",
                                        desc=LONG + " ".join(f"[a](https://h{j}.test/x)" for j in range(c)))]))
              ["link_anatomy"]["documents_by_link_count"]) for c in (2, 3, 5, 6, 10, 11)]
    for c, b in exact:
        label = "2" if c == 2 else "3-5" if c in (3, 5) else "6-10" if c in (6, 10) else "11+"
        assert b[label] == 1 and sum(b.values()) == 1, (c, b)


def test_documents_changed_counts_only_documents_that_contain_links():
    objs = [obj("attack-pattern", "L", "T1001", desc=LONG + " [a](https://x.test/a)"),
            obj("attack-pattern", "P1", "T1002"), obj("attack-pattern", "P2", "T1003")]
    b = dm.analyse(bundle(objs))["link_anatomy"]["strip_targets_policy_B"]
    assert b["documents_changed"] == 1


def test_attack_source_ids_are_not_reported_as_other_source_ids_in_the_same_object():
    o = obj("attack-pattern", "Both", None, refs=[ref("T1001"), ref("T1002", source="other-source")])
    r = dm.analyse(bundle([o]))
    assert r["per_type"]["attack-pattern"]["exactly_one_attack_id"] == 1
    assert r["id_summary"]["id_like_values_from_other_sources"] == {"other-source": 1}
