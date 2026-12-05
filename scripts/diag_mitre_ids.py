"""Diagnostik read-only untuk mitre_attack.json (langkah S1 di docs/DATA_DESIGN_TRACK_B.md; v0.2.0).

v0.2.0 menambah "link_anatomy": host dan jalur tautan markdown, jumlah tautan per dokumen, sintaks tak
terpasangkan, dan dampak kebijakan B (buang target, simpan teks tautan) -- hanya hitungan, hanya untuk mengukur;
tidak ada teks hasil kebijakan yang ditulis. Host dan segmen jalur hanya dicetak bila berbentuk aman.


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
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from clean_cyber_data import clean_text  # noqa: E402

__version__ = "0.2.0"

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


LINK_RE = re.compile(r"\[([^\]\n]+)\]\(([^)\n]+)\)")
EMPTY_TEXT_LINK_RE = re.compile(r"\[\]\([^)\n]*\)")
LINK_OPEN_RE = re.compile(r"\]\(")
URL_RE = re.compile(r"https?://[^\s<>\")\]]+", re.I)
HOST_RE = re.compile(r"\A[a-z0-9.-]{1,60}\Z")
SEGMENT_RE = re.compile(r"\A[A-Za-z0-9_.-]{1,30}\Z")
SCHEME_RE = re.compile(r"\A[a-z0-9+.-]{1,15}\Z")
WHITESPACE_RE = re.compile(r"\s")
TOP_N = 20
LINK_COUNT_BUCKETS = (("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11+", 11, None))


def strip_link_targets(text):
    """Kebijakan B, hanya untuk pengukuran di sini: [teks](tujuan) -> teks."""
    return LINK_RE.sub(r"\1", text)


def classify_target(target):
    """-> (kunci host atau skema, kunci jalur pertama atau None). Nilai disaring agar aman dicetak."""
    parts = target.strip().split()
    try:
        u = urlsplit(parts[0] if parts else "")
    except ValueError:
        return "(unparseable)", None
    if u.scheme in ("http", "https"):
        try:
            host = (u.hostname or "").lower()
        except ValueError:
            return "(unparseable)", None
        host_key = host if HOST_RE.match(host) else "(odd host)"
        seg = u.path.strip("/").split("/")[0] if u.path.strip("/") else ""
        seg_key = "(root)" if not seg else (seg if SEGMENT_RE.match(seg) else "(other)")
        return host_key, seg_key
    if u.scheme:
        return (f"(scheme:{u.scheme})" if SCHEME_RE.match(u.scheme) else "(scheme:odd)"), None
    return "(no scheme)", None


def top_counts(counter, n=TOP_N):
    items = counter.most_common(n)
    return {"items": dict(items), "distinct": len(counter),
            "beyond_top": sum(counter.values()) - sum(c for _, c in items)}


def link_anatomy(texts):
    per_doc, hosts, paths, plain_hosts = [], Counter(), Counter(), Counter()
    n = Counter()
    for text in texts:
        links = LINK_RE.findall(text)
        per_doc.append(len(links))
        n["links"] += len(links)
        n["open_sequences"] += len(LINK_OPEN_RE.findall(text))
        n["empty_text_links"] += len(EMPTY_TEXT_LINK_RE.findall(text))
        for label, target in links:
            host, seg = classify_target(target)
            hosts[host] += 1
            if seg is not None:
                paths[f"{host}/{seg}"] += 1
            if label.strip().lower().startswith(("http://", "https://")):
                n["text_is_url"] += 1
            if ID_RE.match(label.strip()):
                n["text_is_id_shape"] += 1
            if WHITESPACE_RE.search(target.strip()):
                n["target_with_whitespace"] += 1
            if "(" in target:
                n["target_with_open_paren"] += 1
        outside = URL_RE.findall(LINK_RE.sub("", text))
        if outside:
            n["docs_with_plain_url"] += 1
            for u in outside:
                plain_hosts[classify_target(u)[0]] += 1
        stripped = strip_link_targets(text)
        removed = len(text) - len(stripped)
        n["chars_total"] += len(text)
        n["chars_removed"] += removed
        if removed:
            n["docs_changed"] += 1
        if LINK_OPEN_RE.search(stripped):
            n["docs_link_syntax_left"] += 1
        if URL_RE.search(stripped):
            n["docs_url_left"] += 1
    srt = sorted(per_doc)
    size = len(srt)
    buckets = {label: sum(1 for c in per_doc if c >= lo and (hi is None or c <= hi))
               for label, lo, hi in LINK_COUNT_BUCKETS}
    return {
        "documents": size,
        "documents_with_links": sum(1 for c in per_doc if c),
        "links_total": n["links"],
        "links_per_document": {"min": srt[0] if srt else 0, "median": srt[(size - 1) // 2] if srt else 0,
                               "p95": srt[int(0.95 * (size - 1))] if srt else 0, "max": srt[-1] if srt else 0},
        "documents_by_link_count": buckets,
        "hosts": top_counts(hosts),
        "paths": top_counts(paths),
        "link_text": {"is_url": n["text_is_url"], "is_id_shape": n["text_is_id_shape"],
                      "empty_text_links": n["empty_text_links"]},
        "link_target": {"with_whitespace": n["target_with_whitespace"],
                        "with_open_paren": n["target_with_open_paren"]},
        "syntax": {"open_sequences_total": n["open_sequences"], "matched_links": n["links"],
                   "unmatched_open_sequences": n["open_sequences"] - n["links"]},
        "plain_urls_outside_links": {"documents": n["docs_with_plain_url"], "hosts": top_counts(plain_hosts)},
        "strip_targets_policy_B": {
            "documents_changed": n["docs_changed"], "chars_total": n["chars_total"],
            "chars_removed": n["chars_removed"],
            "share_removed_percent": round(100.0 * n["chars_removed"] / n["chars_total"], 2)
            if n["chars_total"] else 0.0,
            "documents_with_link_syntax_left": n["docs_link_syntax_left"],
            "documents_with_url_left": n["docs_url_left"]},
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
        "link_anatomy": link_anatomy([t for _, t in kept]),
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
