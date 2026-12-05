"""Pembangun data siber D-06 v2 untuk Track B (v0.2.0, prototipe; docs/DATA_DESIGN_TRACK_B.md, langkah S2 sampai S5).

Masukan : mitre_attack.json (bundel STIX) dan cwe_train.jsonl ({"text": "CWE-n: nama ..."}).
Keluaran: (prefiks `trackb_` secara default; berkas v1 tidak disentuh)
  {p}cyber_train.jsonl / {p}cyber_eval.jsonl          dokumen {"text"} (format D-06; judul MITRE "{ID}: {nama}")
  {p}cyber_sft_train.jsonl / {p}cyber_sft_eval.jsonl  pasangan {"prompt","response","kind"} (format_cyber_sft)
  {p}cyber_meta_train.jsonl / {p}cyber_meta_eval.jsonl  sidecar sebaris-sebaris: id, kind, type, grup
  {p}manifest.json                                    asal-usul, parameter, hitungan, hash, hasil cek

Aturan (docs/DATA_DESIGN_TRACK_B.md, D12):
- Himpunan objek MITRE sama dengan clean_cyber_data.process_mitre (select_objects); judul memakai ID ATT&CK.
  Objek tanpa tepat satu ID dilewati dan DIHITUNG; ada yang dilewati -> cek keras gagal kecuali --allow-skips.
- Kebijakan tautan markdown WAJIB dipilih: keep (biarkan) atau strip (buang target, simpan teks). Tidak ada default.
  Kebijakan "tulis ulang menjadi teks (ID)" belum diimplementasikan.
- Pasangan unik, tanpa pengulangan baris. Tidak ada dokumen yang dibuang karena mirip.
- Kemiripan dihitung pada bentuk teks yang tautan markdown-nya sudah di-strip (target dibuang, teks disimpan),
  APAPUN kebijakan tautan yang ditulis ke berkas (v0.2.0; D13). Jadi pengelompokan dan semua hitungan lintas split
  tidak bergantung pada --link-policy.
- Split opsi A: dokumen yang mirip (Jaccard shingle kata >= --jaccard pada teks dokumen ATAU pada respons)
  dikelompokkan; seluruh kelompok masuk ke eval atau ke train, dipilih dengan hash berbenih dari ID terkecil
  kelompok sampai eval mencapai --eval-fraction dokumen (overshoot sebesar sisa kelompok terakhir dicatat).
- Cek keras sebelum menulis data: ID unik; setiap dokumen menghasilkan pasangan; prompt unik di dalam train, di
  dalam eval, dan tidak ada yang sama antar split; tidak ada pasangan lintas split dengan Jaccard >= ambang.
  Bila ada yang gagal: hanya manifest (status FAILED_CHECKS) yang ditulis, kode keluar 3, tanpa berkas data.
- Berkas keluaran yang sudah ada tidak pernah ditimpa (kode keluar 2). Teks dokumen tidak pernah dicetak.
Kode keluar: 0 selesai; 2 masukan atau argumen ditolak; 3 cek keras gagal.
"""
import argparse
import hashlib
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_neardup  # noqa: E402
import diag_mitre_ids as dm  # noqa: E402
import format_cyber_sft as fcs  # noqa: E402
from clean_cyber_data import clean_text  # noqa: E402

__version__ = "0.2.0"
POLICIES = ("keep", "strip")
CONTAINMENT_THRESHOLD = 0.8
HIGH_JACCARD = 0.8


# ---------------------------------------------------------------- dokumen
def apply_link_policy(text, policy):
    if policy == "strip":
        return dm.strip_link_targets(text)
    if policy == "keep":
        return text
    raise ValueError(f"kebijakan tautan tidak dikenal: {policy!r}")


def build_mitre_docs(bundle, policy):
    kept, excluded = dm.select_objects(bundle)
    docs, skipped, chars = [], Counter(), Counter()
    for obj, _v1_text in kept:
        attack = [i for s, i in dm.id_candidates(obj) if s == dm.ATTACK_SOURCE]
        if not attack:
            skipped["mitre_no_attack_id"] += 1
            continue
        if len(attack) > 1:
            skipped["mitre_several_attack_ids"] += 1
            continue
        ident = attack[0]
        if not dm.ID_RE.match(ident):
            skipped["mitre_id_shape"] += 1
            continue
        text = clean_text(f"Title: {ident}: {obj.get('name', '')}\nDescription: {obj.get('description', '')}")
        out = apply_link_policy(text, policy)
        chars["before"] += len(text)
        chars["after"] += len(out)
        if out != text:
            chars["docs_changed"] += 1
        docs.append({"id": ident, "kind": "mitre", "type": obj["type"], "text": out})
    return docs, skipped, chars, excluded, kept


def load_cwe_texts(path):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"tidak ada: {p}")
    texts = []
    for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{p.name}: baris {ln}: JSON tidak valid ({e.msg})") from None
        if not isinstance(obj, dict) or not isinstance(obj.get("text"), str):
            raise ValueError(f"{p.name}: baris {ln}: field 'text' (str) tidak ada")
        texts.append(obj["text"])
    return texts


def build_cwe_docs(texts, policy):
    docs, skipped, chars = [], Counter(), Counter()
    for raw in texts:
        text = clean_text(raw)
        m = fcs.CWE_RE.match(text)
        if not m:
            skipped["cwe_unparsed"] += 1
            continue
        out = apply_link_policy(text, policy)
        chars["before"] += len(text)
        chars["after"] += len(out)
        if out != text:
            chars["docs_changed"] += 1
        docs.append({"id": m["name"].split(":")[0].strip(), "kind": "cwe", "type": "cwe", "text": out})
    return docs, skipped, chars


# ---------------------------------------------------------------- kemiripan dan kelompok
def response_of(text):
    parsed = fcs.parse_doc(text)
    return parsed[2] if parsed else ""


def shingle_sets(texts, n):
    return [check_neardup.ngram_hashes(check_neardup.words(t), n) for t in texts]


def overlap_pairs(shingles):
    """Hasilkan (i, j, bersama) untuk i < j yang berbagi minimal satu shingle. Tepat, tanpa sampling."""
    post = defaultdict(list)
    for i, s in enumerate(shingles):
        for h in s:
            post[h].append(i)
    for i, s in enumerate(shingles):
        shared = Counter()
        for h in s:
            shared.update(post[h])
        for j, c in shared.items():
            if j > i:
                yield i, j, c


def jaccard(c, a, b):
    return c / (a + b - c)


class Groups:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def build_groups(docs, shingle_lists, threshold):
    g = Groups(len(docs))
    for shingles in shingle_lists:
        sizes = [len(s) for s in shingles]
        for i, j, c in overlap_pairs(shingles):
            if jaccard(c, sizes[i], sizes[j]) >= threshold:
                g.union(i, j)
    members = defaultdict(list)
    for i in range(len(docs)):
        members[g.find(i)].append(i)
    out = {}
    for idxs in sorted(members.values(), key=min):
        key = min(docs[i]["id"] for i in idxs)
        if key in out:  # ID ganda antar kelompok: kunci dibuat unik; cek ids_unique tetap menggagalkan build
            key = f"{key}#{min(idxs)}"
        out[key] = sorted(idxs)
    return out


def assign_groups(groups, total_docs, fraction, seed):
    """-> (dict indeks_dokumen -> 'train'|'eval', target, realisasi_eval)."""
    target = max(1, round(fraction * total_docs))
    order = sorted(groups, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode("utf-8")).hexdigest())
    side, eval_count = {}, 0
    for key in order:
        to = "eval" if eval_count < target else "train"
        for i in groups[key]:
            side[i] = to
        if to == "eval":
            eval_count += len(groups[key])
    return side, target, eval_count


def cross_split_stats(shingles, side, threshold):
    sizes = [len(s) for s in shingles]
    st = Counter()
    for i, j, c in overlap_pairs(shingles):
        if side[i] == side[j]:
            continue
        jac = jaccard(c, sizes[i], sizes[j])
        if jac >= threshold:
            st["jaccard_ge_threshold"] += 1
        if jac >= HIGH_JACCARD:
            st["jaccard_ge_0.8"] += 1
        e = i if side[i] == "eval" else j
        if c / sizes[e] >= CONTAINMENT_THRESHOLD:
            st["eval_containment_ge_0.8"] += 1
    return {k: st.get(k, 0) for k in ("jaccard_ge_threshold", "jaccard_ge_0.8", "eval_containment_ge_0.8")}


# ---------------------------------------------------------------- prompt
def prompt_stats(pairs):
    resp = defaultdict(set)
    for p in pairs:
        resp[p["prompt"]].add(p["response"])
    return {"pairs": len(pairs), "distinct_prompts": len(resp),
            "conflicting_prompts": sum(1 for r in resp.values() if len(r) > 1)}, set(resp)


# ---------------------------------------------------------------- bangun
def plan(bundle, cwe_texts, params):
    mitre_docs, skip_m, chars_m, excluded, kept = build_mitre_docs(bundle, params["link_policy"])
    cwe_docs, skip_c, chars_c = build_cwe_docs(cwe_texts, params["link_policy"])
    docs = sorted(mitre_docs + cwe_docs, key=lambda d: (d["kind"], d["id"]))
    skipped = skip_m + skip_c
    id_counts = Counter(d["id"] for d in docs)
    dup_ids = sorted(i for i, c in id_counts.items() if c > 1)
    pairs, no_pair = [], 0
    for d in docs:
        pair, _why = fcs.build_pair(d["text"])
        if pair is None:
            no_pair += 1
        pairs.append(pair)
    n = params["ngram"]
    sim_texts = [dm.strip_link_targets(d["text"]) for d in docs]  # bentuk netral untuk kemiripan (D13)
    text_sh = shingle_sets(sim_texts, n)
    resp_sh = shingle_sets([response_of(t) for t in sim_texts], n)
    groups = build_groups(docs, [text_sh, resp_sh], params["jaccard"])
    side, target, realised = assign_groups(groups, len(docs), params["eval_fraction"], params["seed"])
    cross = {"text": cross_split_stats(text_sh, side, params["jaccard"]),
             "response": cross_split_stats(resp_sh, side, params["jaccard"])}
    split_pairs = {s: [pairs[i] for i in range(len(docs)) if pairs[i] is not None and side[i] == s]
                   for s in ("train", "eval")}
    pst_train, prompts_train = prompt_stats(split_pairs["train"])
    pst_eval, prompts_eval = prompt_stats(split_pairs["eval"])
    overlap_prompts = len(prompts_train & prompts_eval)
    comp = {s: dict(sorted(Counter(f"{docs[i]['kind']}:{docs[i]['type']}" for i in range(len(docs))
                                   if side[i] == s).items())) for s in ("train", "eval")}
    sizes = sorted((len(v) for v in groups.values()), reverse=True)
    checks = {
        "ids_unique": not dup_ids,
        "no_skipped_objects": not skipped,
        "every_document_has_a_pair": no_pair == 0,
        "prompts_unique_in_train": pst_train["distinct_prompts"] == pst_train["pairs"],
        "prompts_unique_in_eval": pst_eval["distinct_prompts"] == pst_eval["pairs"],
        "no_prompt_in_both_splits": overlap_prompts == 0,
        "no_cross_split_jaccard_text": cross["text"]["jaccard_ge_threshold"] == 0,
        "no_cross_split_jaccard_response": cross["response"]["jaccard_ge_threshold"] == 0,
        "both_splits_nonempty": bool(pst_train["pairs"]) and bool(pst_eval["pairs"]),
    }
    collections = [dm.short_scalars(o, dm.COLLECTION_FIELDS) for o in bundle["objects"]
                   if isinstance(o, dict) and o.get("type") == dm.COLLECTION_TYPE]
    report = {
        "documents": {"total": len(docs), "mitre": len(mitre_docs), "cwe": len(cwe_docs),
                      "skipped": dict(sorted(skipped.items())), "duplicate_ids": dup_ids[:10],
                      "mitre_excluded_by_v1_filter": dict(sorted(excluded.items())),
                      "documents_without_pair": no_pair},
        "link_policy": {"policy": params["link_policy"],
                        "mitre": {"documents_changed": chars_m["docs_changed"], "chars_before": chars_m["before"],
                                  "chars_after": chars_m["after"]},
                        "cwe": {"documents_changed": chars_c["docs_changed"], "chars_before": chars_c["before"],
                                "chars_after": chars_c["after"]}},
        "attack_source": {"collection_objects": collections,
                          "release": "UNKNOWN (no x-mitre-collection object)" if not collections else "see collection_objects",
                          "x_mitre_attack_spec_version_of_kept": dict(sorted(Counter(
                              o["x_mitre_attack_spec_version"] for o, _ in kept
                              if isinstance(o.get("x_mitre_attack_spec_version"), str)).items()))},
        "split": {"rule": "near-duplicate groups (word shingles on link-stripped text, Jaccard on document text or "
                          "response), whole groups to eval by seeded hash order until the target is reached",
                  "similarity_text": "link-stripped (independent of the link policy)",
                  "seed": params["seed"], "eval_fraction": params["eval_fraction"], "target_eval_documents": target,
                  "eval_documents": realised, "train_documents": len(docs) - realised,
                  "groups": len(groups), "groups_with_more_than_one_document": sum(1 for s in sizes if s > 1),
                  "largest_groups": sizes[:5],
                  "documents_without_shingles": {"text": sum(1 for s in text_sh if not s),
                                                 "response": sum(1 for s in resp_sh if not s)},
                  "composition": comp},
        "cross_split_overlap": cross,
        "prompts": {"train": pst_train, "eval": pst_eval, "in_both_splits": overlap_prompts},
        "checks": checks,
    }
    return docs, pairs, side, groups, report


def write_atomic(path, lines):
    tmp = path.with_name(path.name + ".partial")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            for ln in lines:
                f.write(ln + "\n")
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mitre", type=Path, default=Path("data/cyber_dataset/mitre_attack.json"))
    ap.add_argument("--cwe", type=Path, default=Path("data/cyber_dataset/cwe_train.jsonl"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prefix", default="trackb_")
    ap.add_argument("--link-policy", choices=POLICIES, required=True,
                    help="keep: biarkan tautan; strip: buang target, simpan teks (tanpa default; keputusan pemilik)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-fraction", type=float, default=0.10)
    ap.add_argument("--jaccard", type=float, default=0.5)
    ap.add_argument("--ngram", type=int, default=5)
    ap.add_argument("--allow-skips", action="store_true",
                    help="jangan gagalkan bila ada objek yang dilewati (tetap dihitung di manifest)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if not 0.0 < a.eval_fraction <= 0.5 or not 0.0 < a.jaccard <= 1.0 or a.ngram < 1:
        print("GALAT: --eval-fraction harus di (0, 0.5], --jaccard di (0, 1], --ngram >= 1", file=sys.stderr)
        return 2
    p = a.prefix
    names = {k: f"{p}{v}" for k, v in {
        "train": "cyber_train.jsonl", "eval": "cyber_eval.jsonl",
        "sft_train": "cyber_sft_train.jsonl", "sft_eval": "cyber_sft_eval.jsonl",
        "meta_train": "cyber_meta_train.jsonl", "meta_eval": "cyber_meta_eval.jsonl",
        "manifest": "manifest.json"}.items()}
    existing = [n for n in names.values() if (a.out_dir / n).exists()]
    if existing:
        print(f"GALAT: keluaran sudah ada, tidak ditimpa: {', '.join(existing)}", file=sys.stderr)
        return 2
    try:
        bundle = dm.load_bundle(a.mitre)
        cwe_texts = load_cwe_texts(a.cwe)
    except (ValueError, FileNotFoundError) as e:
        print(f"GALAT: {e}", file=sys.stderr)
        return 2
    params = {"link_policy": a.link_policy, "seed": a.seed, "eval_fraction": a.eval_fraction,
              "jaccard": a.jaccard, "ngram": a.ngram}
    docs, pairs, side, groups, report = plan(bundle, cwe_texts, params)
    checks = dict(report["checks"])
    if a.allow_skips:
        checks["no_skipped_objects"] = True
    failed = sorted(k for k, ok in checks.items() if not ok)
    group_of = {i: key for key, idxs in groups.items() for i in idxs}
    manifest = {
        "tool": {"name": "build_trackb_cyber_data", "version": __version__,
                 "script_sha256": check_neardup.sha256_file(__file__),
                 "format_cyber_sft": fcs.__version__, "check_neardup": check_neardup.__version__,
                 "diag_mitre_ids": dm.__version__, "python": platform.python_version()},
        "arguments": {"prefix": p, "link_policy": a.link_policy, "seed": a.seed, "eval_fraction": a.eval_fraction,
                      "jaccard": a.jaccard, "ngram": a.ngram, "allow_skips": a.allow_skips},
        "inputs": {"mitre": {"name": a.mitre.name, "bytes": a.mitre.stat().st_size,
                             "sha256": check_neardup.sha256_file(a.mitre)},
                   "cwe": {"name": a.cwe.name, "bytes": a.cwe.stat().st_size,
                           "sha256": check_neardup.sha256_file(a.cwe)}},
        "upstream": {"mitre_commit": "UNKNOWN", "cwe_download_url": "UNKNOWN"},
        "report": report, "checks_effective": checks,
        "status": "OK" if not failed else "FAILED_CHECKS", "failed_checks": failed,
    }
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if failed:
        write_atomic(a.out_dir / names["manifest"], [json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)])
        print(f"CEK KERAS GAGAL: {', '.join(failed)}; hanya manifest ditulis ({names['manifest']}).", file=sys.stderr)
        return 3
    outputs = {}
    for s in ("train", "eval"):
        idxs = [i for i in range(len(docs)) if side[i] == s]
        files = {
            f"{s}": [dumps({"text": docs[i]["text"]}) for i in idxs],
            f"sft_{s}": [dumps(pairs[i]) for i in idxs],
            f"meta_{s}": [dumps({"line": n, "id": docs[i]["id"], "kind": docs[i]["kind"], "type": docs[i]["type"],
                                 "group": group_of[i], "group_size": len(groups[group_of[i]])})
                          for n, i in enumerate(idxs, 1)],
        }
        for key, lines in files.items():
            write_atomic(a.out_dir / names[key], lines)
            outputs[names[key]] = {"lines": len(lines), "sha256": check_neardup.sha256_file(a.out_dir / names[key])}
    manifest["outputs"] = outputs
    write_atomic(a.out_dir / names["manifest"], [json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)])
    r = report
    print(f"documents={r['documents']['total']} (mitre={r['documents']['mitre']} cwe={r['documents']['cwe']}) "
          f"train={r['split']['train_documents']} eval={r['split']['eval_documents']} "
          f"groups={r['split']['groups']} policy={a.link_policy} status=OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
