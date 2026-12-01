"""Tes format_cyber_sft.py. Data sintetis; hanya stdlib, tanpa jaringan."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import format_cyber_sft as fc  # noqa: E402

MITRE = "Title: Demo Technique\nDescription: Adversaries may do a demo thing."
CWE = ("CWE-79: Demo Weakness\n\nDescription: Short description.\n\n"
       "Extended Description: Longer explanation.")
CWE_NO_EXT = "CWE-80: Other Weakness\n\nDescription: Only short.\n\nExtended Description:"


def write_jsonl(p, texts):
    p.write_text("".join(json.dumps({"text": t}) + "\n" for t in texts), encoding="utf-8")


def test_render_prompt_format_tepat():
    assert fc.render_prompt("X") == "### User:\nX\n### Assistant:\n"


def test_parse_mitre_dan_cwe():
    assert fc.parse_doc(MITRE) == ("mitre", "Demo Technique", "Adversaries may do a demo thing.")
    assert fc.parse_doc(CWE) == ("cwe", "CWE-79: Demo Weakness",
                                 "Short description. Longer explanation.")


def test_cwe_extended_kosong_setelah_strip_tetap_terbaca():
    # clean_text() men-strip akhir teks sehingga "Extended Description: " kehilangan spasi.
    assert fc.parse_doc(CWE_NO_EXT) == ("cwe", "CWE-80: Other Weakness", "Only short.")


def test_pasangan_berisi_prompt_berakhir_tag_asisten_dan_respons_tanpa_tag():
    pair, why = fc.build_pair(MITRE)
    assert why is None and pair["kind"] == "mitre"
    assert pair["prompt"].startswith(fc.USER_TAG) and pair["prompt"].endswith(fc.ASSISTANT_TAG)
    assert "Demo Technique" in pair["prompt"]
    assert pair["response"] == "Adversaries may do a demo thing."


def test_pemilihan_template_deterministik():
    assert fc.build_pair(MITRE) == fc.build_pair(MITRE)
    names = [f"Name {i}" for i in range(60)]
    used = {fc._pick(fc.MITRE_TEMPLATES, n) for n in names}
    assert used == set(fc.MITRE_TEMPLATES)  # ketiga template benar-benar terpakai


@pytest.mark.parametrize("text,why", [
    ("teks bebas tanpa pola", "unparsed"),
    ("Title: Kosong\nDescription: x\n### User:\nbocor", "role_marker"),
    ("CWE-1: A\n\nDescription:\n\nExtended Description:", "empty"),
])
def test_dokumen_dilewati_dengan_alasan(text, why):
    pair, got = fc.build_pair(text)
    assert pair is None and got == why


def test_format_file_statistik_dan_isi(tmp_path):
    src = tmp_path / "aegis_train.jsonl"
    write_jsonl(src, [MITRE, CWE, CWE_NO_EXT, "tidak cocok", MITRE.replace("Demo", "### Assistant:")])
    out = tmp_path / "aegis_sft_train.jsonl"
    st = fc.format_file(src, out)
    assert st == {"read": 5, "written": 3, "mitre": 1, "cwe": 2, "skipped_unparsed": 1,
                  "skipped_empty": 0, "skipped_role_marker": 1}
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3 and all(set(r) == {"prompt", "response", "kind"} for r in rows)
    assert not list(tmp_path.glob("*.partial"))


def test_menolak_menimpa_dan_nama_split_tidak_cocok(tmp_path):
    src = tmp_path / "a_train.jsonl"
    write_jsonl(src, [MITRE])
    out = tmp_path / "a_sft_train.jsonl"
    fc.format_file(src, out)
    with pytest.raises(FileExistsError):
        fc.format_file(src, out)
    fc.format_file(src, out, overwrite=True)
    with pytest.raises(ValueError):  # train tidak boleh keluar sebagai eval
        fc.format_file(src, tmp_path / "a_sft_eval.jsonl")
    bad = tmp_path / "a_holdout_eval.jsonl"
    write_jsonl(bad, [MITRE])
    with pytest.raises(ValueError):
        fc.format_file(bad, tmp_path / "b_eval.jsonl")
    with pytest.raises(ValueError):
        fc.format_file(tmp_path / "x.jsonl", tmp_path / "y_train.jsonl")


def test_json_rusak_membatalkan_tanpa_meninggalkan_output(tmp_path):
    src = tmp_path / "a_train.jsonl"
    src.write_text(json.dumps({"text": MITRE}) + "\n{rusak\n", encoding="utf-8")
    out = tmp_path / "a_sft_train.jsonl"
    with pytest.raises(ValueError):
        fc.format_file(src, out)
    assert not out.exists() and not list(tmp_path.glob("*.partial"))


# --- Tabrakan prompt (prompt hanya memuat nama objek) ---------------------------------------
SAME_NAME_A = "Title: Local Account\nDescription: Adversaries may list local accounts."
SAME_NAME_B = "Title: Local Account\nDescription: Adversaries may create a local account."


def test_nama_sama_menghasilkan_prompt_identik_walau_respons_beda():
    a, _ = fc.build_pair(SAME_NAME_A)
    b, _ = fc.build_pair(SAME_NAME_B)
    assert a["prompt"] == b["prompt"] and a["response"] != b["response"]


def _format(tmp_path, texts, name="a"):
    src = tmp_path / f"{name}_train.jsonl"
    write_jsonl(src, texts)
    out = tmp_path / f"{name}_sft_train.jsonl"
    fc.format_file(src, out)
    return src, out


def test_find_prompt_conflicts_menghitung_konflik_dan_pengulangan(tmp_path):
    _, out = _format(tmp_path, [SAME_NAME_A, SAME_NAME_B, MITRE.replace("Demo", "Dup"),
                                MITRE.replace("Demo", "Dup"), CWE])
    r = fc.find_prompt_conflicts(out)
    assert r == {"pairs": 5, "distinct_prompts": 3, "conflicting_prompts": 1,
                 "identical_repeats": 1, "example_lines": [[1, 2]]}


def test_find_prompt_conflicts_nol_bila_prompt_unik_dan_cwe_beda_id_unik(tmp_path):
    _, out = _format(tmp_path, [MITRE, CWE, CWE_NO_EXT])
    r = fc.find_prompt_conflicts(out)
    assert (r["pairs"], r["distinct_prompts"]) == (3, 3)
    assert r["conflicting_prompts"] == 0 and r["identical_repeats"] == 0 and r["example_lines"] == []


def test_find_prompt_conflicts_tiga_respons_dihitung_satu_prompt(tmp_path):
    c = SAME_NAME_A.replace("list", "enumerate")
    _, out = _format(tmp_path, [SAME_NAME_A, SAME_NAME_B, c])
    r = fc.find_prompt_conflicts(out)
    assert r["conflicting_prompts"] == 1 and r["distinct_prompts"] == 1 and r["pairs"] == 3


def test_find_prompt_conflicts_menolak_berkas_rusak(tmp_path):
    bad = tmp_path / "x.jsonl"
    bad.write_text('{"prompt": "p", "response": "r"}\n{"prompt": "p"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="baris 2"):
        fc.find_prompt_conflicts(bad)
    bad.write_text('{rusak\n', encoding="utf-8")
    with pytest.raises(ValueError, match="baris 1"):
        fc.find_prompt_conflicts(bad)


def test_main_peringatan_tidak_mengubah_kode_keluar_dan_flag_menjadi_3(tmp_path, capsys):
    src = tmp_path / "a_train.jsonl"
    write_jsonl(src, [SAME_NAME_A, SAME_NAME_B])
    out = tmp_path / "a_sft_train.jsonl"
    assert fc.main(["--input", str(src), "--output", str(out)]) == 0
    cap = capsys.readouterr()
    assert cap.out.strip() == ("read=2 written=2 mitre=2 cwe=0 skipped_unparsed=0 "
                               "skipped_empty=0 skipped_role_marker=0")
    assert "PERINGATAN" in cap.err and "1 prompt punya respons berbeda" in cap.err
    assert "Local Account" not in cap.err  # tidak mencetak teks dokumen
    assert fc.main(["--input", str(src), "--output", str(out), "--overwrite",
                    "--require-unique-prompts"]) == 3
    assert out.exists()  # output tetap ditulis; tidak ada yang dibuang


def test_main_tanpa_tabrakan_tidak_ada_peringatan_dan_flag_lolos(tmp_path, capsys):
    src = tmp_path / "a_train.jsonl"
    write_jsonl(src, [MITRE, CWE])
    out = tmp_path / "a_sft_train.jsonl"
    assert fc.main(["--input", str(src), "--output", str(out), "--require-unique-prompts"]) == 0
    assert capsys.readouterr().err == ""
