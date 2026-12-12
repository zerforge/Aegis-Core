"""Tes build_trackb_cyber_data.py. Data sintetis; hanya stdlib, tanpa jaringan. Tingkat: unit/integrasi kecil (data sintetis)."""
import hashlib
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_trackb_cyber_data as bt  # noqa: E402
import check_neardup  # noqa: E402
import format_cyber_sft as fcs  # noqa: E402

SENTINEL = "ZZ-SENTINEL-TEKS-RAHASIA"


def words(tag, n=40):
    """n kata unik per tag: shingle 5-gram dua tag berbeda tidak pernah sama."""
    return " ".join(f"{tag}w{k}" for k in range(n))


def ref(ident):
    return {"source_name": "mitre-attack", "external_id": ident, "url": "https://example.test/x"}


def mitre_obj(i, desc=None, name=None, typ="attack-pattern", ident=None, refs=None, **extra):
    ident = ident or f"T{1000 + i}"
    o = {"type": typ, "name": name or f"Name{i}",
         "description": desc if desc is not None else words(f"m{i}"),
         "external_references": refs if refs is not None else [ref(ident)]}
    o.update(extra)
    return o


def bundle(objects):
    return {"type": "bundle", "id": "bundle--demo", "spec_version": "2.0", "objects": objects}


def cwe_line(i, desc=None, ext=None):
    d = desc if desc is not None else words(f"c{i}d")
    e = ext if ext is not None else words(f"c{i}e")
    return {"text": f"CWE-{i}: Weakness{i}\n\nDescription: {d}\n\nExtended Description: {e}"}


def write_inputs(tmp_path, objects, cwe_rows):
    m = tmp_path / "mitre.json"
    m.write_text(json.dumps(bundle(objects)), encoding="utf-8")
    c = tmp_path / "cwe.jsonl"
    c.write_text("\n".join(json.dumps(r) for r in cwe_rows) + "\n", encoding="utf-8")
    return m, c


def run(tmp_path, objects, cwe_rows, *extra, out="out", policy="keep", capsys=None):
    m, c = write_inputs(tmp_path, objects, cwe_rows)
    od = tmp_path / out
    args = ["--mitre", str(m), "--cwe", str(c), "--out-dir", str(od), *extra]
    if policy is not None:
        args += ["--link-policy", policy]
    return bt.main(args), od


def standard(n_mitre=40, n_cwe=12):
    return [mitre_obj(i) for i in range(n_mitre)], [cwe_line(1000 + i) for i in range(n_cwe)]


def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines()]


def manifest(od):
    return json.loads((od / "trackb_manifest.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- jalur utama
def test_ok_build_writes_expected_files_and_titles_carry_ids(tmp_path):
    objs, cwe = standard()
    code, od = run(tmp_path, objs, cwe)
    assert code == 0
    names = sorted(p.name for p in od.iterdir())
    assert names == sorted(f"trackb_{n}" for n in (
        "cyber_train.jsonl", "cyber_eval.jsonl", "cyber_sft_train.jsonl", "cyber_sft_eval.jsonl",
        "cyber_meta_train.jsonl", "cyber_meta_eval.jsonl", "manifest.json"))
    docs = read_jsonl(od / "trackb_cyber_train.jsonl") + read_jsonl(od / "trackb_cyber_eval.jsonl")
    assert len(docs) == 52
    mitre = [d["text"] for d in docs if d["text"].startswith("Title: T")]
    assert len(mitre) == 40
    assert all(t.startswith(f"Title: T{1000 + int(t.split('Name')[1].split(chr(10))[0])}: Name") for t in mitre)
    m = manifest(od)
    assert m["status"] == "OK" and m["failed_checks"] == []
    assert m["report"]["documents"] == {**m["report"]["documents"], "total": 52, "mitre": 40, "cwe": 12}
    assert m["upstream"]["mitre_commit"] == "UNKNOWN"


def test_sft_rows_have_exact_loader_contract_and_ids_in_prompt(tmp_path):
    objs, cwe = standard()
    code, od = run(tmp_path, objs, cwe)
    assert code == 0
    for s in ("train", "eval"):
        for row in read_jsonl(od / f"trackb_cyber_sft_{s}.jsonl"):
            assert set(row) == {"prompt", "response", "kind"}
            assert row["prompt"].startswith("### User:\n") and row["prompt"].endswith("\n### Assistant:\n")
            assert row["response"] and row["kind"] in ("mitre", "cwe")
            if row["kind"] == "mitre":
                assert "T10" in row["prompt"]


def test_meta_lines_parallel_documents_and_files_have_no_partial_leftovers(tmp_path):
    objs, cwe = standard()
    code, od = run(tmp_path, objs, cwe)
    assert code == 0
    for s in ("train", "eval"):
        docs = read_jsonl(od / f"trackb_cyber_{s}.jsonl")
        meta = read_jsonl(od / f"trackb_cyber_meta_{s}.jsonl")
        sft = read_jsonl(od / f"trackb_cyber_sft_{s}.jsonl")
        assert len(docs) == len(meta) == len(sft)
        assert [m["line"] for m in meta] == list(range(1, len(meta) + 1))
        for d, mm in zip(docs, meta):
            assert mm["id"] in d["text"]
    assert not list(od.glob("*.partial"))


def test_default_prefix_is_trackb_and_v1_files_are_untouched(tmp_path):
    objs, cwe = standard()
    od = tmp_path / "out"
    od.mkdir()
    v1 = od / "aegis_sec_v2_train.jsonl"
    v1.write_text("v1\n", encoding="utf-8")
    m, c = write_inputs(tmp_path, objs, cwe)
    assert bt.main(["--mitre", str(m), "--cwe", str(c), "--out-dir", str(od), "--link-policy", "keep"]) == 0
    assert v1.read_text(encoding="utf-8") == "v1\n"
    assert all(p.name.startswith("trackb_") for p in od.iterdir() if p != v1)


def test_eval_share_close_to_target_and_both_splits_nonempty(tmp_path):
    objs, cwe = standard(80, 20)
    code, od = run(tmp_path, objs, cwe)
    assert code == 0
    sp = manifest(od)["report"]["split"]
    assert sp["target_eval_documents"] == 10
    assert sp["eval_documents"] == 10 and sp["train_documents"] == 90
    assert len(read_jsonl(od / "trackb_cyber_eval.jsonl")) == 10


# ---------------------------------------------------------------- kebijakan tautan
def test_link_policy_has_no_default(tmp_path):
    objs, cwe = standard()
    with pytest.raises(SystemExit) as e:
        run(tmp_path, objs, cwe, policy=None)
    assert e.value.code == 2


def test_link_policy_rejects_unknown_value(tmp_path):
    objs, cwe = standard()
    with pytest.raises(SystemExit) as e:
        run(tmp_path, objs, cwe, policy="rewrite")
    assert e.value.code == 2


@pytest.mark.parametrize("policy", ["keep", "strip"])
def test_link_policy_applies_to_mitre_and_cwe_and_is_counted(tmp_path, policy):
    link = "[Name Z](https://attack.mitre.org/software/S9999)"
    objs, cwe = standard(30, 12)
    objs[0] = mitre_obj(0, desc=words("m0") + " see " + link + " end")
    cwe[0] = cwe_line(1000, desc=words("c0d") + " see [Ref](https://cwe.test/x) end")
    code, od = run(tmp_path, objs, cwe, policy=policy)
    assert code == 0
    text = "\n".join((od / f"trackb_cyber_{s}.jsonl").read_text(encoding="utf-8") for s in ("train", "eval"))
    m = manifest(od)["report"]["link_policy"]
    assert m["policy"] == policy
    if policy == "keep":
        assert "](https://attack.mitre.org/software/S9999)" in text and "](https://cwe.test/x)" in text
        assert m["mitre"]["documents_changed"] == 0 and m["cwe"]["documents_changed"] == 0
        assert m["mitre"]["chars_after"] == m["mitre"]["chars_before"]
    else:
        assert "](" not in text and "Name Z end" in text and "see Ref end" in text
        assert m["mitre"]["documents_changed"] == 1 and m["cwe"]["documents_changed"] == 1
        assert m["mitre"]["chars_before"] - m["mitre"]["chars_after"] == len("(https://attack.mitre.org/software/S9999)") + 2
        assert m["cwe"]["chars_before"] - m["cwe"]["chars_after"] == len("(https://cwe.test/x)") + 2


def test_citation_markers_still_removed_like_v1(tmp_path):
    objs, cwe = standard(30, 12)
    objs[3] = mitre_obj(3, desc=words("m3") + " (Citation: Foo 2020) tail")
    code, od = run(tmp_path, objs, cwe)
    assert code == 0
    text = "".join((od / f"trackb_cyber_{s}.jsonl").read_text(encoding="utf-8") for s in ("train", "eval"))
    assert "(Citation" not in text


# ---------------------------------------------------------------- objek yang dilewati
def test_object_with_zero_or_two_attack_ids_is_skipped_counted_and_fails_check(tmp_path, capsys):
    objs, cwe = standard(30, 12)
    objs.append(mitre_obj(100, refs=[]))
    objs.append(mitre_obj(101, refs=[ref("T2001"), ref("T2002")]))
    objs.append(mitre_obj(102, ident="X12"))
    code, od = run(tmp_path, objs, cwe)
    assert code == 3
    assert sorted(p.name for p in od.iterdir()) == ["trackb_manifest.json"]
    m = manifest(od)
    assert m["status"] == "FAILED_CHECKS" and "no_skipped_objects" in m["failed_checks"]
    assert m["report"]["documents"]["skipped"] == {"mitre_id_shape": 1, "mitre_no_attack_id": 1,
                                                    "mitre_several_attack_ids": 1}
    assert "no_skipped_objects" in capsys.readouterr().err


def test_allow_skips_builds_and_still_counts(tmp_path):
    objs, cwe = standard(30, 12)
    objs.append(mitre_obj(100, refs=[]))
    code, od = run(tmp_path, objs, cwe, "--allow-skips")
    assert code == 0
    m = manifest(od)
    assert m["report"]["documents"]["skipped"] == {"mitre_no_attack_id": 1}
    assert m["report"]["documents"]["total"] == 42
    assert m["checks_effective"]["no_skipped_objects"] is True
    assert m["report"]["checks"]["no_skipped_objects"] is False


def test_unparsed_cwe_doc_is_counted_not_silent(tmp_path):
    objs, cwe = standard(30, 12)
    cwe.append({"text": "bukan format CWE sama sekali " + words("zz")})
    code, od = run(tmp_path, objs, cwe)
    assert code == 3
    assert manifest(od)["report"]["documents"]["skipped"] == {"cwe_unparsed": 1}


def test_v1_filter_exclusions_are_reported(tmp_path):
    objs, cwe = standard(30, 12)
    objs.append(mitre_obj(200, revoked=True))
    objs.append(mitre_obj(201, x_mitre_deprecated=True))
    objs.append(mitre_obj(202, typ="relationship"))
    code, od = run(tmp_path, objs, cwe)
    assert code == 0
    ex = manifest(od)["report"]["documents"]["mitre_excluded_by_v1_filter"]
    assert ex == {"deprecated": 1, "revoked": 1, "type_not_used": 1}


# ---------------------------------------------------------------- kelompok dan split
def side_of(od, ident):
    for s in ("train", "eval"):
        for mm in read_jsonl(od / f"trackb_cyber_meta_{s}.jsonl"):
            if mm["id"] == ident:
                return s
    raise AssertionError(ident)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_near_duplicate_documents_always_share_a_side(tmp_path, seed):
    base = words("dup", 60)
    objs, cwe = standard(60, 10)
    objs.append(mitre_obj(300, desc=base, name="DupA", ident="T3000"))
    objs.append(mitre_obj(301, desc=base + " extra", name="DupB", ident="T3001"))
    objs.append(mitre_obj(302, desc="added " + base, name="DupC", ident="T3002"))
    code, od = run(tmp_path, objs, cwe, "--seed", str(seed))
    assert code == 0
    assert len({side_of(od, i) for i in ("T3000", "T3001", "T3002")}) == 1
    metas = [mm for s in ("train", "eval") for mm in read_jsonl(od / f"trackb_cyber_meta_{s}.jsonl")]
    groups = {mm["id"]: (mm["group"], mm["group_size"]) for mm in metas}
    assert groups["T3000"] == groups["T3001"] == groups["T3002"] == ("T3000", 3)


def test_response_only_similarity_links_documents_with_different_titles(tmp_path):
    shared = words("resp", 8)  # 4 shingle; judul panjang dan berbeda -> Jaccard dokumen < 0.5
    objs, cwe = standard(60, 10)
    objs.append(mitre_obj(300, desc=shared, name=words("tA", 40), ident="T3000"))
    objs.append(mitre_obj(301, desc=shared, name=words("tB", 40), ident="T3001"))
    m, c = write_inputs(tmp_path, objs, cwe)
    docs, *_ = bt.plan(json.loads(m.read_text(encoding="utf-8")), bt.load_cwe_texts(c),
                       {"link_policy": "keep", "seed": 42, "eval_fraction": 0.1, "jaccard": 0.5, "ngram": 5})
    texts = [d["text"] for d in docs]
    sh = bt.shingle_sets(texts, 5)
    i, j = [k for k, d in enumerate(docs) if d["id"] in ("T3000", "T3001")]
    c_shared = len(sh[i] & sh[j])
    assert bt.jaccard(c_shared, len(sh[i]), len(sh[j])) < 0.5  # dokumen tidak terhubung lewat teks penuh
    for seed in range(1, 7):
        code, od = run(tmp_path, objs, cwe, "--seed", str(seed), out=f"o{seed}")
        assert code == 0
        assert side_of(od, "T3000") == side_of(od, "T3001")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_cross_split_pair_reaches_threshold_verified_independently(tmp_path, seed):
    rng = random.Random(seed)
    objs, cwe = [], [cwe_line(1000 + i) for i in range(10)]
    for k in range(30):
        base = words(f"cl{k}", 50)
        for v in range(rng.randint(1, 4)):
            objs.append(mitre_obj(k * 10 + v, desc=base + (" tweak" * v), name=f"N{k}v{v}", ident=f"T{2000 + k * 10 + v}"))
    code, od = run(tmp_path, objs, cwe, "--seed", str(seed))
    assert code == 0
    tr = [d["text"] for d in read_jsonl(od / "trackb_cyber_train.jsonl")]
    ev = [d["text"] for d in read_jsonl(od / "trackb_cyber_eval.jsonl")]
    sh_t = bt.shingle_sets(tr, 5)
    sh_e = bt.shingle_sets(ev, 5)
    worst = max((len(a & b) / len(a | b) for a in sh_e for b in sh_t if a and b), default=0.0)
    assert worst < 0.5
    assert manifest(od)["report"]["cross_split_overlap"]["text"]["jaccard_ge_threshold"] == 0


def test_cross_split_check_fails_when_groups_are_forced_apart(tmp_path):
    base = words("dup", 60)
    docs = [{"id": "A"}, {"id": "B"}]
    sh = bt.shingle_sets([base, base + " x"], 5)
    st = bt.cross_split_stats(sh, {0: "train", 1: "eval"}, 0.5)
    assert st["jaccard_ge_threshold"] == 1 and st["jaccard_ge_0.8"] == 1 and st["eval_containment_ge_0.8"] == 1
    assert bt.cross_split_stats(sh, {0: "eval", 1: "eval"}, 0.5) == {
        "jaccard_ge_threshold": 0, "jaccard_ge_0.8": 0, "eval_containment_ge_0.8": 0}
    assert docs  # tidak dipakai


def test_assign_groups_keeps_groups_whole_reaches_target_and_depends_on_seed():
    groups = {f"G{k:03d}": [3 * k, 3 * k + 1, 3 * k + 2] if k % 5 == 0 else [3 * k] for k in range(40)}
    # indeks harus unik dan padat: bangun ulang
    idx, fixed = 0, {}
    for key, members in groups.items():
        fixed[key] = list(range(idx, idx + len(members)))
        idx += len(members)
    total = idx
    side, target, realised = bt.assign_groups(fixed, total, 0.1, 42)
    assert set(side) == set(range(total))
    for members in fixed.values():
        assert len({side[i] for i in members}) == 1
    assert sum(1 for v in side.values() if v == "eval") == realised >= target
    assert realised - target < max(len(m) for m in fixed.values())
    other = bt.assign_groups(fixed, total, 0.1, 43)[0]
    assert other != side
    assert bt.assign_groups(fixed, total, 0.1, 42)[0] == side


def test_assignment_uses_smallest_id_of_group_as_key_not_order(tmp_path):
    base = words("dup", 60)
    objs, cwe = standard(60, 10)
    a = [mitre_obj(300, desc=base, name="DupA", ident="T3000"), mitre_obj(301, desc=base + " e", name="DupB", ident="T3001")]
    code1, od1 = run(tmp_path, objs + a, cwe, out="o1")
    code2, od2 = run(tmp_path, list(reversed(objs)) + list(reversed(a)), list(reversed(cwe)), out="o2")
    assert code1 == code2 == 0
    for i in ("T3000", "T3001", "T1005", "CWE-1003"):
        assert side_of(od1, i) == side_of(od2, i)
    for n in ("trackb_cyber_train.jsonl", "trackb_cyber_eval.jsonl", "trackb_cyber_sft_train.jsonl"):
        assert (od1 / n).read_bytes() == (od2 / n).read_bytes(), n


def test_overlap_pairs_matches_brute_force():
    rng = random.Random(7)
    pool = [f"s{k}" for k in range(25)]
    sets = [set(rng.sample(pool, rng.randint(0, 10))) for _ in range(30)]
    got = {(i, j): c for i, j, c in bt.overlap_pairs(sets)}
    want = {(i, j): len(sets[i] & sets[j]) for i in range(30) for j in range(i + 1, 30) if sets[i] & sets[j]}
    assert got == want


def test_documents_without_shingles_are_reported_not_grouped(tmp_path):
    objs, cwe = standard(60, 10)
    objs.append(mitre_obj(400, desc="one two three four " * 8, name="Short", ident="T4000"))  # <5 kata unik? tetap ada shingle
    objs.append(mitre_obj(401, desc="x" * 150, name="Mono", ident="T4001"))  # 1 kata
    code, od = run(tmp_path, objs, cwe)
    assert code == 0
    ws = manifest(od)["report"]["split"]["documents_without_shingles"]
    assert ws["response"] == 1  # respons satu kata tidak punya 5-gram


# ---------------------------------------------------------------- prompt unik
def test_duplicate_document_ids_and_prompts_fail_hard_check(tmp_path):
    objs, cwe = standard(30, 12)
    cwe.append(dict(cwe[0]))  # dokumen identik
    code, od = run(tmp_path, objs, cwe)
    assert code == 3
    failed = manifest(od)["failed_checks"]
    assert "ids_unique" in failed
    # dokumen identik jatuh di sisi yang sama: tepat satu sisi yang gagal keunikan prompt
    assert ("prompts_unique_in_train" in failed) != ("prompts_unique_in_eval" in failed)


def test_same_id_different_text_still_fails_ids_unique(tmp_path):
    objs, cwe = standard(30, 12)
    objs.append(mitre_obj(500, ident="T1005", name="Other"))
    code, od = run(tmp_path, objs, cwe)
    assert code == 3 and "ids_unique" in manifest(od)["failed_checks"]


def test_single_document_input_fails_both_splits_nonempty(tmp_path):
    code, od = run(tmp_path, [mitre_obj(0)], [])
    assert code == 3
    assert "both_splits_nonempty" in manifest(od)["failed_checks"]


# ---------------------------------------------------------------- determinisme dan keamanan
def test_two_builds_are_byte_identical(tmp_path):
    objs, cwe = standard(70, 15)
    code1, od1 = run(tmp_path, objs, cwe, out="a")
    code2, od2 = run(tmp_path, objs, cwe, out="b")
    assert code1 == code2 == 0
    for p in sorted(od1.iterdir()):
        assert hashlib.sha256(p.read_bytes()).hexdigest() == hashlib.sha256((od2 / p.name).read_bytes()).hexdigest(), p.name


def test_manifest_hashes_match_files_and_inputs(tmp_path):
    objs, cwe = standard()
    m_path, c_path = write_inputs(tmp_path, objs, cwe)
    od = tmp_path / "out"
    assert bt.main(["--mitre", str(m_path), "--cwe", str(c_path), "--out-dir", str(od), "--link-policy", "keep"]) == 0
    m = manifest(od)
    assert m["inputs"]["mitre"]["sha256"] == hashlib.sha256(m_path.read_bytes()).hexdigest()
    assert m["inputs"]["cwe"]["bytes"] == c_path.stat().st_size
    for name, info in m["outputs"].items():
        raw = (od / name).read_bytes()
        assert info["sha256"] == hashlib.sha256(raw).hexdigest()
        assert info["lines"] == raw.count(b"\n")
    assert m["tool"]["script_sha256"] == check_neardup.sha256_file(bt.__file__)


def test_release_unknown_without_collection_and_reported_with_one(tmp_path):
    objs, cwe = standard()
    code, od = run(tmp_path, objs, cwe, out="a")
    assert code == 0 and "UNKNOWN" in manifest(od)["report"]["attack_source"]["release"]
    coll = {"type": "x-mitre-collection", "name": "Enterprise ATT&CK", "x_mitre_version": "99.9"}
    code, od = run(tmp_path, objs + [coll], cwe, out="b")
    src = manifest(od)["report"]["attack_source"]
    assert code == 0 and src["collection_objects"][0]["x_mitre_version"] == "99.9"
    assert "UNKNOWN" not in src["release"]


def test_existing_outputs_are_never_overwritten(tmp_path):
    objs, cwe = standard()
    m, c = write_inputs(tmp_path, objs, cwe)
    od = tmp_path / "out"
    od.mkdir()
    keep = od / "trackb_cyber_eval.jsonl"
    keep.write_text("PUNYA PEMILIK\n", encoding="utf-8")
    assert bt.main(["--mitre", str(m), "--cwe", str(c), "--out-dir", str(od), "--link-policy", "keep"]) == 2
    assert keep.read_text(encoding="utf-8") == "PUNYA PEMILIK\n"
    assert sorted(p.name for p in od.iterdir()) == ["trackb_cyber_eval.jsonl"]


def test_second_run_into_same_dir_is_refused(tmp_path):
    objs, cwe = standard()
    m, c = write_inputs(tmp_path, objs, cwe)
    args = ["--mitre", str(m), "--cwe", str(c), "--out-dir", str(tmp_path / "o"), "--link-policy", "keep"]
    assert bt.main(args) == 0
    assert bt.main(args) == 2


def test_no_document_text_is_printed(tmp_path, capsys):
    objs, cwe = standard(30, 12)
    objs[0] = mitre_obj(0, desc=words("m0") + " " + SENTINEL)
    code, _ = run(tmp_path, objs, cwe)
    out = capsys.readouterr()
    assert code == 0 and SENTINEL not in out.out + out.err
    objs.append(mitre_obj(600, refs=[]))
    code, od = run(tmp_path, objs, cwe, out="o2")
    out = capsys.readouterr()
    assert code == 3 and SENTINEL not in out.out + out.err
    assert SENTINEL not in (od / "trackb_manifest.json").read_text(encoding="utf-8")


def test_failed_check_does_not_leave_data_files_even_with_existing_dir(tmp_path):
    objs, cwe = standard(30, 12)
    objs.append(mitre_obj(100, refs=[]))
    code, od = run(tmp_path, objs, cwe)
    assert code == 3
    assert [p.name for p in od.iterdir()] == ["trackb_manifest.json"]


# ---------------------------------------------------------------- masukan buruk
def test_bad_inputs_exit_2_with_clear_message(tmp_path, capsys):
    objs, cwe = standard()
    m, c = write_inputs(tmp_path, objs, cwe)
    od = str(tmp_path / "o")
    base = ["--out-dir", od, "--link-policy", "keep"]
    assert bt.main(["--mitre", str(tmp_path / "nope.json"), "--cwe", str(c), *base]) == 2
    assert "tidak ada" in capsys.readouterr().err
    assert bt.main(["--mitre", str(m), "--cwe", str(tmp_path / "nope.jsonl"), *base]) == 2
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"text": "ok"}\n{rusak\n', encoding="utf-8")
    assert bt.main(["--mitre", str(m), "--cwe", str(bad), *base]) == 2
    assert "baris 2" in capsys.readouterr().err
    notext = tmp_path / "notext.jsonl"
    notext.write_text('{"teks": "x"}\n', encoding="utf-8")
    assert bt.main(["--mitre", str(m), "--cwe", str(notext), *base]) == 2
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("extra", [["--eval-fraction", "0"], ["--eval-fraction", "0.6"], ["--jaccard", "0"],
                                    ["--jaccard", "1.5"], ["--ngram", "0"]])
def test_invalid_numeric_parameters_exit_2(tmp_path, extra):
    objs, cwe = standard()
    code, od = run(tmp_path, objs, cwe, *extra)
    assert code == 2 and not od.exists()


def test_not_a_bundle_exit_2(tmp_path):
    _, c = write_inputs(tmp_path, [], [cwe_line(1)])
    m = tmp_path / "list.json"
    m.write_text("[]", encoding="utf-8")
    assert bt.main(["--mitre", str(m), "--cwe", str(c), "--out-dir", str(tmp_path / "o"), "--link-policy", "keep"]) == 2


# ---------------------------------------------------------------- unit kecil
def test_apply_link_policy_values():
    t = "a [b](http://x.test/y) c"
    assert bt.apply_link_policy(t, "keep") == t
    assert bt.apply_link_policy(t, "strip") == "a b c"
    with pytest.raises(ValueError):
        bt.apply_link_policy(t, "rewrite")


def test_prompt_stats_counts_conflicts_and_distinct():
    pairs = [{"prompt": "p1", "response": "a"}, {"prompt": "p1", "response": "b"}, {"prompt": "p2", "response": "a"}]
    st, prompts = bt.prompt_stats(pairs)
    assert st == {"pairs": 3, "distinct_prompts": 2, "conflicting_prompts": 1} and prompts == {"p1", "p2"}


def test_response_of_matches_format_cyber_sft_parse():
    text = "Title: T1001: Foo\nDescription: isi respons"
    assert bt.response_of(text) == fcs.parse_doc(text)[2] == "isi respons"
    assert bt.response_of("tidak dikenal") == ""


# ---------------------------------------------------------------- batas dan tambahan
def test_boundary_parameter_values_are_accepted(tmp_path):
    objs, cwe = standard(40, 12)
    code, od = run(tmp_path, objs, cwe, "--eval-fraction", "0.5", "--jaccard", "1.0", out="o")
    assert code == 0
    assert manifest(od)["report"]["split"]["eval_documents"] == 26


def test_cross_split_stats_thresholds_are_distinct_for_containment_and_high_jaccard():
    # eval = indeks 1 mengandung 85 dari 100 shingle train: Jaccard 0.74, containment eval 0.85 (di bawah 0.9)
    a = set(range(100))
    b = set(range(85)) | {1000 + k for k in range(15)}
    st = bt.cross_split_stats([a, b], {0: "train", 1: "eval"}, 0.5)
    assert st == {"jaccard_ge_threshold": 1, "jaccard_ge_0.8": 0, "eval_containment_ge_0.8": 1}
    # himpunan bagian: Jaccard 0.85 (>= 0.8, < 0.9)
    st = bt.cross_split_stats([set(range(100)), set(range(85))], {0: "train", 1: "eval"}, 0.5)
    assert st == {"jaccard_ge_threshold": 1, "jaccard_ge_0.8": 1, "eval_containment_ge_0.8": 1}
    # train yang berada di dalam eval: containment dihitung terhadap eval
    st = bt.cross_split_stats([set(range(100)), set(range(85))], {0: "eval", 1: "train"}, 0.5)
    assert st["eval_containment_ge_0.8"] == 1


def test_jaccard_threshold_is_inclusive():
    a, b = set(range(10)), set(range(5)) | {100 + k for k in range(5)}  # 5/15 = 0.33
    c, d = set(range(10)), set(range(5))  # 5/10 = 0.5 tepat
    docs = [{"id": "A"}, {"id": "B"}]
    assert bt.build_groups(docs, [[c, d]], 0.5) == {"A": [0, 1]}
    assert bt.build_groups(docs, [[a, b]], 0.5) == {"A": [0], "B": [1]}


def test_duplicate_id_groups_get_unique_keys_and_all_documents_assigned():
    docs = [{"id": "X"}, {"id": "X"}, {"id": "Y"}]
    sets = [{1, 2, 3}, {7, 8, 9}, {20, 21}]
    groups = bt.build_groups(docs, [sets], 0.5)
    assert sorted(i for v in groups.values() for i in v) == [0, 1, 2] and len(groups) == 3
    assert len(set(groups)) == 3


def test_same_id_same_name_different_text_flags_prompt_in_both_splits(tmp_path):
    objs, cwe = standard(40, 12)
    objs.append(mitre_obj(700, desc=words("dupA"), name="Same", ident="T7000"))
    objs.append(mitre_obj(701, desc=words("dupB"), name="Same", ident="T7000"))
    found = False
    for seed in range(1, 25):
        code, od = run(tmp_path, objs, cwe, "--seed", str(seed), out=f"o{seed}")
        assert code == 3
        if "no_prompt_in_both_splits" in manifest(od)["failed_checks"]:
            found = True
            assert manifest(od)["report"]["prompts"]["in_both_splits"] == 1
            break
    assert found


def test_blank_lines_in_cwe_file_are_ignored(tmp_path):
    objs, cwe = standard(40, 12)
    m, c = write_inputs(tmp_path, objs, cwe)
    c.write_text("\n" + c.read_text(encoding="utf-8").replace("\n", "\n\n   \n") , encoding="utf-8")
    assert bt.main(["--mitre", str(m), "--cwe", str(c), "--out-dir", str(tmp_path / "o"), "--link-policy", "keep"]) == 0
    assert manifest(tmp_path / "o")["report"]["documents"]["cwe"] == 12


def test_ngram_parameter_is_used():
    assert len(bt.shingle_sets(["a b c d"], 2)[0]) == 3
    assert bt.shingle_sets(["a b c d"], 5)[0] == set()


def test_exit_codes_and_manifest_for_clean_run_have_no_failed_checks(tmp_path):
    objs, cwe = standard()
    code, od = run(tmp_path, objs, cwe)
    m = manifest(od)
    assert code == 0 and all(m["checks_effective"].values()) and set(m["checks_effective"]) == {
        "ids_unique", "no_skipped_objects", "every_document_has_a_pair", "prompts_unique_in_train",
        "prompts_unique_in_eval", "no_prompt_in_both_splits", "no_cross_split_jaccard_text",
        "no_cross_split_jaccard_response", "both_splits_nonempty"}


def test_eval_target_uses_rounding_and_is_at_least_one(tmp_path):
    objs, cwe = standard(46, 12)  # 58 dokumen: 5,8 -> 6 (round), bukan 5 (int)
    code, od = run(tmp_path, objs, cwe, out="a")
    assert code == 0 and manifest(od)["report"]["split"]["target_eval_documents"] == 6
    objs, cwe = standard(3, 1)  # 4 dokumen: 0,4 -> tetap 1
    code, od = run(tmp_path, objs, cwe, out="b")
    assert code == 0 and manifest(od)["report"]["split"]["target_eval_documents"] == 1
    assert len(read_jsonl(od / "trackb_cyber_eval.jsonl")) == 1


def test_text_only_similarity_links_documents_even_when_responses_differ(tmp_path):
    shared_name = words("longname", 60)
    objs, cwe = standard(60, 10)
    objs.append(mitre_obj(300, desc=words("rA", 8), name=shared_name, ident="T3000"))
    objs.append(mitre_obj(301, desc=words("rB", 8), name=shared_name, ident="T3001"))
    for seed in range(1, 7):
        code, od = run(tmp_path, objs, cwe, "--seed", str(seed), out=f"o{seed}")
        assert code == 0
        assert side_of(od, "T3000") == side_of(od, "T3001")


def test_containment_is_measured_against_the_eval_side():
    ev, tr = set(range(100)), set(range(70))  # train di dalam eval: 70/100 = 0,7 (< 0,8); bukan 70/70
    st = bt.cross_split_stats([ev, tr], {0: "eval", 1: "train"}, 0.5)
    assert st == {"jaccard_ge_threshold": 1, "jaccard_ge_0.8": 0, "eval_containment_ge_0.8": 0}
    st = bt.cross_split_stats([ev, tr], {0: "train", 1: "eval"}, 0.5)
    assert st["eval_containment_ge_0.8"] == 1


def test_document_without_pair_fails_check_and_is_counted(tmp_path):
    objs, cwe = standard(30, 12)
    objs.append(mitre_obj(800, desc=words("m800") + " ### User: injeksi peran", name="Role", ident="T8000"))
    code, od = run(tmp_path, objs, cwe)
    assert code == 3
    m = manifest(od)
    assert "every_document_has_a_pair" in m["failed_checks"]
    assert m["report"]["documents"]["documents_without_pair"] == 1


def test_duplicate_prompts_are_detected_on_each_side(tmp_path):
    objs, cwe = standard(40, 12)
    cwe.append(dict(cwe[0]))
    seen = set()
    for seed in range(1, 40):
        code, od = run(tmp_path, objs, cwe, "--seed", str(seed), out=f"o{seed}")
        assert code == 3
        seen |= {c for c in manifest(od)["failed_checks"] if c.startswith("prompts_unique")}
    assert seen == {"prompts_unique_in_train", "prompts_unique_in_eval"}


def test_cross_split_hard_checks_fire_if_grouping_is_bypassed(tmp_path, monkeypatch):
    base = words("dup", 60)
    objs, cwe = standard(40, 12)
    objs.append(mitre_obj(300, desc=base, name="DupA", ident="T3000"))
    objs.append(mitre_obj(301, desc=base + " x", name="DupB", ident="T3001"))

    def bad_assign(groups, total, fraction, seed):
        order = sorted(groups)
        side = {}
        for key in order:
            for i in groups[key]:
                side[i] = "eval" if i % 2 else "train"  # memecah kelompok
        return side, 1, sum(1 for v in side.values() if v == "eval")

    monkeypatch.setattr(bt, "assign_groups", bad_assign)
    code, od = run(tmp_path, objs, cwe)
    assert code == 3
    failed = manifest(od)["failed_checks"]
    assert "no_cross_split_jaccard_text" in failed and "no_cross_split_jaccard_response" in failed


# ---------------------------------------------------------------- v0.2.0: kemiripan pada teks yang di-strip (D13)
def linked(prose, urls):
    """Kalimat dengan tautan: teks tautan sama, URL berbeda per dokumen."""
    return " ".join(f"[{w}]({u}/{k})" for k, (w, u) in enumerate(zip(prose.split(), urls)))


def test_similarity_is_computed_on_link_stripped_text_for_both_policies(tmp_path):
    prose = words("same", 50)
    objs, cwe = standard(60, 10)
    objs.append(mitre_obj(300, desc=linked(prose, ["https://a.test/x"] * 50), name="DupA", ident="T3000"))
    objs.append(mitre_obj(301, desc=linked(prose, ["https://b.test/yyyyyy"] * 50), name="DupB", ident="T3001"))
    m, c = write_inputs(tmp_path, objs, cwe)
    params = {"link_policy": "keep", "seed": 42, "eval_fraction": 0.1, "jaccard": 0.5, "ngram": 5}
    docs, *_ = bt.plan(json.loads(m.read_text(encoding="utf-8")), bt.load_cwe_texts(c), params)
    raw = bt.shingle_sets([d["text"] for d in docs if d["id"] in ("T3000", "T3001")], 5)
    assert bt.jaccard(len(raw[0] & raw[1]), len(raw[0]), len(raw[1])) < 0.5  # mentah: URL berbeda menyembunyikan
    for policy in ("keep", "strip"):
        for seed in range(1, 7):
            code, od = run(tmp_path, objs, cwe, "--seed", str(seed), out=f"{policy}{seed}", policy=policy)
            assert code == 0
            assert side_of(od, "T3000") == side_of(od, "T3001")
            metas = {mm["id"]: mm["group"] for s in ("train", "eval")
                     for mm in read_jsonl(od / f"trackb_cyber_meta_{s}.jsonl")}
            assert metas["T3000"] == metas["T3001"] == "T3000"


def test_split_is_identical_under_keep_and_strip_and_written_text_still_follows_the_policy(tmp_path):
    prose = words("same", 50)
    objs, cwe = standard(60, 10)
    objs.append(mitre_obj(300, desc=linked(prose, ["https://a.test/x"] * 50), name="DupA", ident="T3000"))
    objs.append(mitre_obj(301, desc=linked(prose, ["https://b.test/yyyyyy"] * 50), name="DupB", ident="T3001"))
    code1, k = run(tmp_path, objs, cwe, out="k", policy="keep")
    code2, s = run(tmp_path, objs, cwe, out="s", policy="strip")
    assert code1 == code2 == 0
    for n in ("trackb_cyber_meta_train.jsonl", "trackb_cyber_meta_eval.jsonl"):
        assert (k / n).read_bytes() == (s / n).read_bytes(), n
    mk, ms = manifest(k)["report"]["split"], manifest(s)["report"]["split"]
    for key in ("groups", "groups_with_more_than_one_document", "largest_groups", "eval_documents", "composition"):
        assert mk[key] == ms[key]
    assert mk["similarity_text"].startswith("link-stripped")
    text_k = "".join((k / f"trackb_cyber_{x}.jsonl").read_text(encoding="utf-8") for x in ("train", "eval"))
    text_s = "".join((s / f"trackb_cyber_{x}.jsonl").read_text(encoding="utf-8") for x in ("train", "eval"))
    assert "](https://a.test/x" in text_k and "](" not in text_s


def test_strip_builds_are_deterministic_and_report_version_0_2_0(tmp_path):
    objs, cwe = standard(70, 15)
    _, s1 = run(tmp_path, objs, cwe, out="s1", policy="strip")
    _, s2 = run(tmp_path, objs, cwe, out="s2", policy="strip")
    for p in sorted(s1.iterdir()):
        assert p.read_bytes() == (s2 / p.name).read_bytes()
    assert manifest(s1)["tool"]["version"] == "0.2.0"


def test_full_text_similarity_uses_stripped_text_on_its_own(tmp_path):
    # judul panjang sama dengan URL berbeda; deskripsi berbeda total -> hanya kemiripan teks penuh yang menghubungkan
    title = words("ttl", 120)
    objs, cwe = standard(60, 10)
    objs.append(mitre_obj(300, desc=words("dA", 8), name=linked(title, ["https://a.test/x"] * 120), ident="T3000"))
    objs.append(mitre_obj(301, desc=words("dB", 8), name=linked(title, ["https://b.test/yyyyyy"] * 120), ident="T3001"))
    for seed in range(1, 7):
        code, od = run(tmp_path, objs, cwe, "--seed", str(seed), out=f"o{seed}")
        assert code == 0
        assert side_of(od, "T3000") == side_of(od, "T3001")


def test_response_similarity_uses_stripped_text_on_its_own(tmp_path):
    # respons pendek sama dengan URL berbeda; judul panjang dan berbeda total -> hanya kemiripan respons yang menghubungkan
    objs, cwe = standard(60, 10)
    shared = words("rsp", 8)
    objs.append(mitre_obj(300, desc=linked(shared, ["https://a.test/x"] * 8), name=words("tA", 40), ident="T3000"))
    objs.append(mitre_obj(301, desc=linked(shared, ["https://b.test/yyyyyy"] * 8), name=words("tB", 40), ident="T3001"))
    for seed in range(1, 7):
        code, od = run(tmp_path, objs, cwe, "--seed", str(seed), out=f"o{seed}")
        assert code == 0
        assert side_of(od, "T3000") == side_of(od, "T3001")


# ---------------------------------------------------------------- DA-10: celah dari mutation run (statistik laporan, batas parameter)
def test_manifest_split_statistics_match_independent_recount_from_sidecar(tmp_path):
    base = words("dupx", 60)
    pair = words("dupy", 60)
    objs, cwe = standard(60, 10)
    objs += [mitre_obj(300, desc=base, name="DupA", ident="T3000"),
             mitre_obj(301, desc=base + " extra", name="DupB", ident="T3001"),
             mitre_obj(302, desc="added " + base, name="DupC", ident="T3002"),
             mitre_obj(310, desc=pair, name="PairA", ident="T3100"),
             mitre_obj(311, desc=pair + " extra", name="PairB", ident="T3101")]
    code, od = run(tmp_path, objs, cwe)
    assert code == 0
    rep = manifest(od)["report"]
    metas = {s: read_jsonl(od / f"trackb_cyber_meta_{s}.jsonl") for s in ("train", "eval")}
    sizes = {}
    for s in metas:
        for mm in metas[s]:
            sizes[mm["group"]] = mm["group_size"]
    assert sorted(sizes.values(), reverse=True)[:5] == [3, 2, 1, 1, 1]
    sp = rep["split"]
    assert sp["groups"] == len(sizes)
    assert sp["groups_with_more_than_one_document"] == 2
    assert sp["largest_groups"] == [3, 2, 1, 1, 1]
    assert sp["documents_without_shingles"]["text"] == 0
    for s in ("train", "eval"):
        want = {}
        for mm in metas[s]:
            key = f"{mm['kind']}:{mm['type']}"
            want[key] = want.get(key, 0) + 1
        assert sp["composition"][s] == dict(sorted(want.items()))
        assert rep["prompts"][s]["pairs"] == len(read_jsonl(od / f"trackb_cyber_sft_{s}.jsonl"))
    assert len(metas["train"]) != len(metas["eval"])  # sisi berbeda ukuran: penukaran train/eval akan terdeteksi


def test_prompt_stats_same_response_twice_is_not_a_conflict():
    pairs = [{"prompt": "p1", "response": "a"}, {"prompt": "p1", "response": "a"}, {"prompt": "p2", "response": "b"}]
    st, _ = bt.prompt_stats(pairs)
    assert st == {"pairs": 3, "distinct_prompts": 2, "conflicting_prompts": 0}


def test_ngram_lower_bound_is_one_inclusive(tmp_path):
    objs, cwe = standard()
    code, od = run(tmp_path, objs, cwe, "--ngram", "1", out="n1")
    assert code == 0 and manifest(od)["arguments"]["ngram"] == 1



def test_defaults_seed_42_ngram_5_are_recorded_and_out_dir_is_required(tmp_path):
    objs, cwe = standard()
    code, od = run(tmp_path, objs, cwe)
    assert code == 0
    args = manifest(od)["arguments"]
    assert args["seed"] == 42 and args["ngram"] == 5
    with pytest.raises(SystemExit) as e:
        bt.main(["--mitre", "m.json", "--cwe", "c.jsonl", "--link-policy", "keep"])
    assert e.value.code == 2


def test_output_serialisation_keeps_non_ascii_literal_sorts_keys_and_indents_manifest(tmp_path):
    objs, cwe = standard()
    objs[0] = mitre_obj(0, desc=words("m0") + " café — test")
    code, od = run(tmp_path, objs, cwe)
    assert code == 0
    raw = (od / "trackb_cyber_train.jsonl").read_text(encoding="utf-8") + \
        (od / "trackb_cyber_eval.jsonl").read_text(encoding="utf-8")
    assert "café" in raw and "\\u00e9" not in raw
    meta_line = (od / "trackb_cyber_meta_train.jsonl").read_text(encoding="utf-8").splitlines()[0]
    keys = list(json.loads(meta_line, object_pairs_hook=lambda p: p))
    assert [k for k, _ in keys] == sorted(k for k, _ in keys)
    mtext = (od / "trackb_manifest.json").read_text(encoding="utf-8")
    assert mtext.splitlines()[1].startswith('  "') and not mtext.splitlines()[1].startswith('   ')
    top = [k for k, _ in json.loads(mtext, object_pairs_hook=lambda p: p)]
    assert top == sorted(top)


def test_existing_empty_out_dir_is_accepted(tmp_path):
    objs, cwe = standard()
    (tmp_path / "out").mkdir()
    code, od = run(tmp_path, objs, cwe)
    assert code == 0 and (od / "trackb_manifest.json").exists()
