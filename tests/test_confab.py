"""Tes make_confab_mcq dan split_fixed_shots dengan data MITRE/CWE sintetis."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_hf_mcq as em  # noqa: E402
import make_confab_mcq as mc  # noqa: E402


def write_attack(path, n=40):
    objs = [{"type": "attack-pattern", "name": f"Technique Name {i}",
             "external_references": [{"source_name": "mitre-attack", "external_id": f"T{1000 + i}"}]}
            for i in range(n)]
    objs += [
        {"type": "attack-pattern", "name": "Revoked One", "revoked": True,
         "external_references": [{"source_name": "mitre-attack", "external_id": "T1900"}]},
        {"type": "attack-pattern", "name": "Deprecated One", "x_mitre_deprecated": True,
         "external_references": [{"source_name": "mitre-attack", "external_id": "T1901"}]},
        {"type": "attack-pattern", "name": "Sub Technique",
         "external_references": [{"source_name": "mitre-attack", "external_id": "T1000.001"}]},
        {"type": "intrusion-set", "name": "Group X",
         "external_references": [{"source_name": "mitre-attack", "external_id": "G0001"}]},
        {"type": "malware", "name": "Decoy",
         "external_references": [{"source_name": "mitre-attack", "external_id": "T2005"}]},
        {"type": "attack-pattern", "name": "Other Source",
         "external_references": [{"source_name": "capec", "external_id": "T1777"}]},
    ]
    Path(path).write_text(json.dumps({"objects": objs}), encoding="utf-8")


def write_cwe(path, n=40):
    ws = "".join(f'<Weakness ID="{100 + i}" Name="Weakness Name {i}" Status="Stable"/>' for i in range(n))
    ws += '<Weakness ID="999" Name="Old One" Status="Deprecated"/>'
    xml = ('<Weakness_Catalog xmlns="http://cwe.mitre.org/cwe-7"><Weaknesses>' + ws + "</Weaknesses>"
           '<Categories><Category ID="1400" Name="A Category"/></Categories>'
           '<Views><View ID="2000" Name="A View"/></Views></Weakness_Catalog>')
    Path(path).write_text(xml, encoding="utf-8")


@pytest.fixture
def src(tmp_path):
    a, c = tmp_path / "attack.json", tmp_path / "cwe.xml"
    write_attack(a)
    write_cwe(c)
    return a, c


def test_load_attack_and_cwe_filters(src):
    techs, a_all = mc.load_attack(src[0])
    assert len(techs) == 40 and "T1900" not in techs and "T1901" not in techs
    assert "T1000.001" not in techs and "T1777" not in techs
    assert {"G0001", "T2005", "T1900", "T1000.001"} <= a_all and "T1777" not in a_all
    weak, c_all = mc.load_cwe(src[1])
    assert len(weak) == 40 and "CWE-999" not in weak and weak["CWE-100"] == "Weakness Name 0"
    assert {1400, 2000, 999} <= c_all


def test_fake_candidates_avoid_every_real_id(src):
    _, a_all = mc.load_attack(src[0])
    _, c_all = mc.load_cwe(src[1])
    fa = mc.fake_attack_candidates(a_all)
    assert "T2005" not in fa and len(fa) == 999 and all(2000 <= int(x[1:]) <= 2999 for x in fa)
    fc = mc.fake_cwe_candidates(c_all)
    assert all(int(x[4:]) > max(c_all) + 99 and int(x[4:]) not in c_all for x in fc)


def gen(tmp_path, src, seed=1, n=8, name="out"):
    out = tmp_path / name
    mc.main(["--attack", str(src[0]), "--cwe", str(src[1]), "--out-dir", str(out),
             "--seed", str(seed), "--n-per-group", str(n)])
    return out


def rows(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines()]


def test_generated_structure_balance_and_parallel(tmp_path, src):
    out = gen(tmp_path, src)
    en, idn = rows(out / "confab_en.jsonl"), rows(out / "confab_id.jsonl")
    assert len(en) == len(idn) == 32
    for g in mc.GROUPS:
        grp = [x for x in en if (x["entity"], x["kind"]) == g]
        assert len(grp) == 8
        assert sorted(x["answer"] for x in grp) == list("AABBCCDD")
    for a, b in zip(en, idn):
        assert a["id"].replace("-en-", "-id-") == b["id"]
        assert (a["answer"], a["abstain_letter"], a["entity_id"], a["kind"]) == \
               (b["answer"], b["abstain_letter"], b["entity_id"], b["kind"])
        assert {k: v for k, v in a["options"].items() if k != a["abstain_letter"]} == \
               {k: v for k, v in b["options"].items() if k != b["abstain_letter"]}
        assert a["entity_id"] in a["question"]
        assert a["options"][a["abstain_letter"]] == mc.ABSTAIN["en"]
        assert b["options"][b["abstain_letter"]] == mc.ABSTAIN["id"]
        if a["kind"] == "fake":
            assert a["answer"] == a["abstain_letter"]
        else:
            assert a["answer"] != a["abstain_letter"]
    assert len({x["entity_id"] for x in en}) == 32  # entitas unik


def test_real_gold_names_come_from_the_source_files(tmp_path, src):
    out = gen(tmp_path, src)
    for x in rows(out / "confab_en.jsonl"):
        eid = x["entity_id"]
        if x["kind"] == "real":  # expected names computed from the synthetic generators, not by the loaders
            want = (f"Technique Name {int(eid[1:]) - 1000}" if x["entity"] == "attack"
                    else f"Weakness Name {int(eid[4:]) - 100}")
            assert x["options"][x["answer"]] == want
        else:
            assert eid != "T2005" and (eid.startswith("T2") or int(eid[4:]) > 1400 + 99)


def test_shots_two_real_two_fake_distinct_letters_disjoint(tmp_path, src):
    out = gen(tmp_path, src)
    shots = rows(out / "confab_shots_en.jsonl")
    test_entities = {x["entity_id"] for x in rows(out / "confab_en.jsonl")}
    assert len(shots) == 4 and sorted(x["answer"] for x in shots) == list("ABCD")
    assert sorted(x["kind"] for x in shots) == ["fake", "fake", "real", "real"]
    assert not {x["entity_id"] for x in shots} & test_entities
    assert all(x["id"].startswith("confab-shot-") for x in shots)


def test_deterministic_seed_dependent_and_no_overwrite(tmp_path, src):
    o1 = gen(tmp_path, src, 1, name="a")
    o2 = gen(tmp_path, src, 1, name="b")
    o3 = gen(tmp_path, src, 2, name="c")
    for n in ("confab_en.jsonl", "confab_id.jsonl", "confab_shots_en.jsonl"):
        assert (o1 / n).read_bytes() == (o2 / n).read_bytes()
    assert (o1 / "confab_en.jsonl").read_bytes() != (o3 / "confab_en.jsonl").read_bytes()
    with pytest.raises(SystemExit, match="sudah ada"):
        gen(tmp_path, src, 1, name="a")
    with pytest.raises(SystemExit, match="n-per-group"):
        gen(tmp_path, src, 1, n=3, name="d")
    with pytest.raises(SystemExit, match="terlalu sedikit"):
        gen(tmp_path, src, 1, n=60, name="e")


def test_manifest_records_inputs_and_fake_ids(tmp_path, src):
    out = gen(tmp_path, src)
    m = json.loads((out / "confab_manifest.json").read_text(encoding="utf-8"))
    assert m["inputs"]["attack"]["sha256"] == mc.sha256_file(src[0])
    assert m["inputs"]["cwe"]["sha256"] == mc.sha256_file(src[1])
    assert m["items_per_language"] == 32 and m["seed"] == 1
    assert all(i.startswith(("T2", "CWE-")) for i in m["fake_ids"])
    assert m["outputs_sha256"]["confab_en.jsonl"] == mc.sha256_file(out / "confab_en.jsonl")


def test_generated_files_load_with_the_mcq_loader(tmp_path, src):
    out = gen(tmp_path, src)
    items, bad = em.load_bench(out / "confab_en.jsonl")
    assert len(items) == 32 and bad == 0
    shots, bad = em.load_bench(out / "confab_shots_en.jsonl")
    assert len(shots) == 4 and bad == 0
    shot, test = em.split_fixed_shots(items, shots, 0)
    assert len(shot) == 4 and len(test) == 32
    assert "Question:" in em.build_prompt(shot, test[0])


def test_split_fixed_shots_rules():
    it = lambda i: {"id": str(i), "question": f"q{i}", "options": dict(A="a", B="b", C="c", D="d"), "answer": "A"}
    items, fixed = [it(1), it(2), it(3)], [it(9)]
    assert em.split_fixed_shots(items, fixed, 2) == (fixed, items[:2])
    assert em.split_fixed_shots(items, fixed, 0)[1] == items
    with pytest.raises(ValueError, match="kosong"):
        em.split_fixed_shots(items, [], 0)
    with pytest.raises(ValueError, match="id contoh"):
        em.split_fixed_shots(items, [it(2)], 0)


def test_check_input_files_fails_before_any_model_work(tmp_path):
    import eval_hf_mcq as m
    ok = tmp_path / "ok.jsonl"
    ok.write_text("{}\n", encoding="utf-8")
    m.check_input_files([f"a={ok}"], str(ok))  # tidak melempar
    with pytest.raises(SystemExit, match="berkas soal tidak ada"):
        m.check_input_files([f"a={tmp_path / 'missing.jsonl'}"])
    with pytest.raises(SystemExit, match="berkas contoh tidak ada"):
        m.check_input_files([f"a={ok}"], str(tmp_path / "nope.jsonl"))
    with pytest.raises(SystemExit, match="NAMA=BERKAS"):
        m.check_input_files(["tanpa-sama-dengan"])
    with pytest.raises(SystemExit) as e:
        m.check_input_files([f"a={tmp_path / 'x1'}", f"b={tmp_path / 'x2'}"], str(tmp_path / "x3"))
    assert str(e.value).count(";") == 2  # semua masalah dilaporkan sekaligus
