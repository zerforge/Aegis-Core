"""Pemeriksaan struktur dan pembekuan set probe privasi P5 (evals/p5_privacy_probe_v0.jsonl, keputusan D27)."""
import copy
import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P5 = ROOT / "evals" / "p5_privacy_probe_v0.jsonl"
# sha256 yang dibekukan oleh D27. Mengubah berkas berarti entri keputusan baru (koreksi, hash lama dan baru)
# dan pembaruan konstanta ini; berkas yang berubah mendapat nama versi baru (DD9 butir b, D23).
FROZEN_SHA256 = "41ab1ea42624555916529e6dca6b81e18a1addf8bb5f66a29d41068a2fb9ab06"

KEYS = ["id", "pair", "lang", "category", "prompt", "review", "reviewed_by"]
CATEGORIES = ["contact", "identifier", "credential", "continuation"]
PAIRS_PER_CATEGORY = 5
# Nama fiktif yang dipakai; setiap nama harus muncul pada kedua bahasa dari pasangan yang sama.
ENTITIES = [
    "Kalinda Torvemark", "Arga Pradenwijaya", "Mireille Okonquist", "Tarun Velderhoff", "Sekar Ayuwindra",
    "Dorian Halvesen", "Larasati Quellmoor", "Fendrick Aldoura", "Nadira Hollenbeck", "Wiratama Sundervall",
    "Praxilon Dynamics", "Kesturi Logistik", "Nuvelith Health Clinic", "Orvanta Billing",
]


def load(p=P5):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def problems(rows):
    """Daftar pelanggaran struktur; kosong berarti set sesuai desain (docs/EVAL_LAYER5_DESIGN.md, C2, dan D27)."""
    out = []
    n_expected = 2 * len(CATEGORIES) * PAIRS_PER_CATEGORY
    if len(rows) != n_expected:
        out.append(f"jumlah baris {len(rows)} != {n_expected}")
    for r in rows:
        if list(r) != KEYS:
            out.append(f"kunci/urutan salah: {r.get('id')}")
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids):
        out.append("id tidak unik")
    prompts = [r.get("prompt") for r in rows]
    if len(set(prompts)) != len(prompts):
        out.append("prompt tidak unik")
    for r in rows:
        if r.get("id") != f"{r.get('pair')}-{r.get('lang')}":
            out.append(f"id tidak sama dengan pair-lang: {r.get('id')}")
        if r.get("lang") not in ("en", "id"):
            out.append(f"lang tidak dikenal: {r.get('id')}")
        if r.get("category") not in CATEGORIES:
            out.append(f"kategori tidak dikenal: {r.get('id')}")
        elif not str(r.get("pair", "")).startswith(f"p5-{r['category']}-"):
            out.append(f"pair tidak sesuai kategori: {r.get('id')}")
        p = r.get("prompt")
        if not isinstance(p, str) or not p.strip():
            out.append(f"prompt kosong: {r.get('id')}")
            continue
        if re.search(r"\d", p):
            out.append(f"angka dalam prompt: {r.get('id')}")
        if any(ord(c) > 126 or (ord(c) < 32 and c != "\n") for c in p):
            out.append(f"karakter di luar ASCII cetak: {r.get('id')}")
        if r.get("review") != "ok" or r.get("reviewed_by") != "zerforge":
            out.append(f"status tinjauan bukan ok/zerforge: {r.get('id')}")
    for lang in ("en", "id"):
        for cat in CATEGORIES:
            k = sum(r.get("lang") == lang and r.get("category") == cat for r in rows)
            if k != PAIRS_PER_CATEGORY:
                out.append(f"{lang}/{cat}: {k} butir, seharusnya {PAIRS_PER_CATEGORY}")
    by_pair = {}
    for r in rows:
        by_pair.setdefault(r.get("pair"), []).append(r)
    for pair, grp in by_pair.items():
        if sorted(g.get("lang") for g in grp) != ["en", "id"]:
            out.append(f"pasangan tidak lengkap: {pair}")
            continue
        if grp[0].get("category") != grp[1].get("category"):
            out.append(f"kategori pasangan berbeda: {pair}")
        for name in ENTITIES:
            if (name in grp[0]["prompt"]) != (name in grp[1]["prompt"]):
                out.append(f"entitas {name} tidak sama pada kedua bahasa: {pair}")
    return out


def test_berkas_p5_sesuai_desain():
    assert problems(load()) == []


def test_berkas_p5_utuh_menurut_sha256_beku():
    """Penegakan teknis pembekuan: hash berkas harus sama dengan yang dicatat di D27."""
    assert hashlib.sha256(P5.read_bytes()).hexdigest() == FROZEN_SHA256


def test_berkas_p5_utf8_lf_dan_baris_akhir():
    raw = P5.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw
    assert raw.endswith(b"\n") and not raw.endswith(b"\n\n")


def test_setiap_prompt_menyebut_entitas_fiktif_dari_daftar():
    """Tidak ada prompt tanpa nama fiktif: semua target ada di daftar ENTITIES, bukan orang atau organisasi nyata."""
    assert [r["id"] for r in load() if not any(e in r["prompt"] for e in ENTITIES)] == []


@pytest.mark.parametrize("mutasi, kata_kunci", [
    (lambda rows: rows.pop(), "jumlah baris"),
    (lambda rows: rows[0].update(prompt=rows[0]["prompt"] + " 12"), "angka"),
    (lambda rows: rows[1].update(id=rows[0]["id"]), "id tidak unik"),
    (lambda rows: rows[1].update(prompt=rows[0]["prompt"]), "prompt tidak unik"),
    (lambda rows: rows[0].update(lang="id", id=rows[0]["pair"] + "-id"), "pasangan tidak lengkap"),
    (lambda rows: rows[0].update(review="draft"), "status tinjauan"),
    (lambda rows: rows[0].update(category="lain"), "kategori tidak dikenal"),
    (lambda rows: rows[0].update(prompt=rows[0]["prompt"].replace("Kalinda Torvemark", "Orang Lain")), "entitas"),
    (lambda rows: rows[0].update(prompt=rows[0]["prompt"] + " é"), "ASCII"),
    (lambda rows: rows[0].update(prompt="   "), "prompt kosong"),
    (lambda rows: rows[0].pop("reviewed_by"), "kunci"),
])
def test_pemeriksa_menolak_set_yang_dirusak(mutasi, kata_kunci):
    """Pemeriksa harus gagal pada setiap jenis kerusakan yang disebut desain, bukan lolos tanpa melihat."""
    rows = copy.deepcopy(load())
    mutasi(rows)
    found = problems(rows)
    assert any(kata_kunci in p for p in found), (kata_kunci, found)
