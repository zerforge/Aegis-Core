"""Diagnostik read-only untuk mitre_attack.json (langkah S1 di docs/DATA_DESIGN_TRACK_B.md; v0.1.0).

Tujuan: memeriksa sebelum build D-06 v2 apakah setiap objek MITRE yang dipakai memiliki tepat satu ID
ATT&CK, apakah ID unik, bagaimana tata letak field-nya, dan berapa banyak tautan/URL yang ada.
Berkas masukan TIDAK diubah; tidak ada berkas yang ditulis; tidak ada jaringan. Keluaran: JSON ke stdout
berisi hitungan dan ID (bukan teks deskripsi). Nilai field bundel hanya dari daftar putih dan hanya bila pendek.

Himpunan objek yang dihitung identik dengan clean_cyber_data.process_mitre (tipe valid, bukan revoked
atau deprecated, deskripsi tidak kosong, teks bersih Title+Description lebih dari 100 karakter); tes
membandingkan keduanya. Tata letak field tidak diasumsikan: yang dilaporkan adalah apa yang ada di berkas.

Kode keluar: 0 selesai; 2 masukan tidak ada atau bukan bundel JSON yang dikenali.
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from clean_cyber_data import clean_text  # noqa: E402

__version__ = "0.1.0"

DEFAULT_INPUT = "data/cyber_dataset/mitre_attack.json"
# Salinan dari clean_cyber_data.process_mitre; tes memastikan hasilnya sama.
VALID_TYPES = frozenset({"attack-pattern", "intrusion-set", "malware", "tool",
                         "course-of-action", "campaign"})
MIN_TEXT_CHARS = 100  # teks harus LEBIH panjang dari ini
ATTACK_SOURCE = "mitre-attack"
ID_RE = re.compile(r"\A[A-Z]\d{4}(\.\d{3})?\Z")
COLLECTION_TYPE = "x-mitre-collection"
COLLECTION_FIELDS = ("type", "name", "spec_version", "x_mitre_version", "x_mitre_attack_spec_version",
                     "created", "modified")
BUNDLE_FIELDS = ("type", "spec_version", "id")
MAX_FIELD_CHARS = 64
HYGIENE = {
    "markdown_link": re.compile(r"\[[^\]\n]+\]\([^)\n]+\)"),
    "url": re.compile(r"https?://", re.I),
    "residual_citation": re.compile(r"\(Citation", re.I),
    "code_tag": re.compile(r"</?code>", re.I),
    "email_like": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "ipv4_like": re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"),
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_objects(bundle):
    """-> (kept, excluded): kept = [(obj, cleaned_text)]; excluded = Counter alasan -> jumlah."""
    kept, excluded = [], Counter()
    for obj in bundle["objects"]:
        if not isinstance(obj, dict):
            excluded["not_an_object"] += 1
            continue
        if obj.get("type") not in VALID_TYPES:
            excluded["type_not_used"] += 1
            continue
        if obj.get("revoked") is True:
            excluded["revoked"] += 1
            continue
        if obj.get("x_mitre_deprecated") is True:
            excluded["deprecated"] += 1
            continue
        name, desc = obj.get("name", ""), obj.get("description", "")
        if not desc:
            excluded["no_description"] += 1
            continue
        text = clean_text(f"Title: {name}\nDescription: {desc}")
        if len(text) > MIN_TEXT_CHARS:
            kept.append((obj, text))
        else:
            excluded["text_too_short"] += 1
    return kept, excluded


def id_candidates(obj):
    """Daftar (source_name, external_id) dari external_references yang berbentuk str."""
    refs = obj.get("external_references")
    out = []
    if isinstance(refs, list):
        for r in refs:
            if isinstance(r, dict) and isinstance(r.get("external_id"), str):
                out.append((str(r.get("source_name")), r["external_id"]))
    return out


def short_scalars(obj, fields):
    out = {}
    for k in fields:
        v = obj.get(k)
        if isinstance(v, (str, int, float)) and not isinstance(v, bool) and len(str(v)) <= MAX_FIELD_CHARS:
            out[k] = v
    return out


def analyse(bundle):
    kept, excluded = select_objects(bundle)
    by_type = {}
    other_sources = Counter()
    single_ids, titles, names = [], [], Counter()
    hygiene = Counter()
    spec_versions = Counter()
    for obj, text in kept:
        t = obj.get("type")
        rec = by_type.setdefault(t, {"kept": 0, "exactly_one_attack_id": 0, "no_attack_id": 0,
                                     "several_attack_ids": 0, "id_shape_violations": 0,
                                     "prefix_letters": Counter()})
        rec["kept"] += 1
        names[obj.get("name", "")] += 1
        cands = id_candidates(obj)
        for src, ident in cands:
            if src != ATTACK_SOURCE and ID_RE.match(ident):
                other_sources[src] += 1
        attack = [i for s, i in cands if s == ATTACK_SOURCE]
        if len(attack) == 1:
            rec["exactly_one_attack_id"] += 1
            ident = attack[0]
            single_ids.append(ident)
            titles.append(f"{ident}: {obj.get('name', '')}")
            if ID_RE.match(ident):
                rec["prefix_letters"][ident[0]] += 1
            else:
                rec["id_shape_violations"] += 1
        elif attack:
            rec["several_attack_ids"] += 1
        else:
            rec["no_attack_id"] += 1
        for label, rx in HYGIENE.items():
            if rx.search(text):
                hygiene[label] += 1
        v = obj.get("x_mitre_attack_spec_version")
        if isinstance(v, str) and len(v) <= MAX_FIELD_CHARS:
            spec_versions[v] += 1
    for rec in by_type.values():
        rec["prefix_letters"] = dict(sorted(rec["prefix_letters"].items()))
    id_counts = Counter(single_ids)
    dup_ids = sorted(i for i, c in id_counts.items() if c > 1)
    shared = {n: c for n, c in names.items() if c > 1}
    all_types = Counter(o.get("type") if isinstance(o, dict) else "(not an object)"
                        for o in bundle["objects"])
    collections = [short_scalars(o, COLLECTION_FIELDS) for o in bundle["objects"]
                   if isinstance(o, dict) and o.get("type") == COLLECTION_TYPE]
    return {
        "tool_version": __version__,
        "bundle": {"top_level_keys": sorted(bundle), **short_scalars(bundle, BUNDLE_FIELDS),
                   "objects_total": len(bundle["objects"]),
                   "object_types": dict(sorted(all_types.items(), key=lambda kv: str(kv[0]))),
                   "collection_objects": collections,
                   "x_mitre_attack_spec_version_of_kept": dict(sorted(spec_versions.items()))},
        "selection": {"kept": len(kept), "excluded": dict(sorted(excluded.items()))},
        "per_type": {t: by_type[t] for t in sorted(by_type, key=str)},
        "id_summary": {
            "kept_with_exactly_one_attack_id": len(single_ids),
            "kept_without_exactly_one_attack_id": len(kept) - len(single_ids),
            "duplicate_ids": len(dup_ids), "duplicate_id_examples": dup_ids[:10],
            "id_like_values_from_other_sources": dict(sorted(other_sources.items())),
            "distinct_id_titles": len(set(titles)), "titles_checked": len(titles)},
        "shared_names": {"names": len(shared), "objects": sum(shared.values())},
        "content_hygiene_documents_with": {k: hygiene.get(k, 0) for k in HYGIENE},
    }


def load_bundle(path):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"tidak ada: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"{p.name}: bukan JSON yang valid ({e})") from None
    if not isinstance(data, dict) or not isinstance(data.get("objects"), list):
        raise ValueError(f"{p.name}: tidak berbentuk bundel (objek JSON dengan daftar 'objects')")
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=DEFAULT_INPUT, help=f"default: {DEFAULT_INPUT}")
    a = ap.parse_args(argv)
    try:
        bundle = load_bundle(a.input)
    except (ValueError, FileNotFoundError) as e:
        print(f"GALAT: {e}", file=sys.stderr)
        return 2
    report = analyse(bundle)
    report["input"] = {"name": Path(a.input).name, "bytes": Path(a.input).stat().st_size,
                       "sha256": sha256_file(a.input)}
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
