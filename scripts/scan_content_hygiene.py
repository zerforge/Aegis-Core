"""Pemindai higiene konten untuk data Track B (v0.1.0, read-only; docs/DATA_DESIGN_TRACK_B.md DD7, DA-7; DECISIONS D14).

Memindai {prefix}cyber_{train,eval}.jsonl (kolom "text") beserta sidecar {prefix}cyber_meta_{train,eval}.jsonl
(id, kind) dan MELAPORKAN HITUNGAN: dokumen yang memuat tiap kelas, per jenis (mitre/cwe) dan per split,
ditambah ID dokumen dan potongan pendek. Alat ini tidak mengubah, menghapus atau menulis data.

Kelas (pola dideklarasikan di sini, bukan diputuskan per dokumen):
  url, email_like, ipv4_like, code_tag, residual_citation          (sama dengan diag_mitre_ids.py)
  hex_32 / hex_40 / hex_64 / hex_other   deretan heksadesimal >= 32 karakter (panjang 32/40/64 = bentuk MD5/SHA-1/SHA-256)
  base64_like       >= 40 karakter [A-Za-z0-9+/] dengan huruf besar, huruf kecil dan angka sekaligus
  aws_access_key, github_token, slack_token, private_key_block, jwt_like   bentuk token yang dikenal
  credential_assignment   kata password/secret/api key/token diikuti : atau = dan nilai >= 6 karakter
                          (dugaan positif palsu tinggi pada teks keamanan: baca sebagai petunjuk)
Pola ini heuristik: kecocokan BUKAN bukti rahasia nyata dan ketiadaan kecocokan BUKAN bukti tidak ada rahasia.

Keluaran: JSON ke stdout (dan ke --out bila diberikan; menolak menimpa). Potongan hanya ditampilkan penuh untuk
kelas yang tidak sensitif (url, ipv4_like); kelas lain dimasker (4 karakter awal + panjang). Teks dokumen tidak
pernah dicetak. Kode keluar: 0 selesai; 2 masukan ditolak.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

__version__ = "0.1.0"
SPLITS = ("train", "eval")
MAX_IDS_PER_CLASS = 15
MAX_FRAGMENT = 80
MAX_HITS_PER_DOC = 3

CLASSES = {
    "url": re.compile(r"https?://[^\s<>\")\]]+", re.I),
    "email_like": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "ipv4_like": re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"),
    "code_tag": re.compile(r"</?code>", re.I),
    "residual_citation": re.compile(r"\(Citation", re.I),
    "hex_long": re.compile(r"(?<![0-9A-Za-z])[0-9a-fA-F]{32,}(?![0-9A-Za-z])"),
    "base64_like": re.compile(r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/]{40,}={0,2}(?![A-Za-z0-9+/=_-])"),
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    "slack_token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
    "private_key_block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "jwt_like": re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}"),
    "credential_assignment": re.compile(
        r"\b(?:password|passwd|secret|api[_ -]?key|access[_ -]?token|token)\b\s*[:=]\s*\S{6,}", re.I),
}
SHOW_FULL = frozenset({"url", "ipv4_like", "code_tag", "residual_citation"})


def hex_subclass(s):
    return {32: "hex_32", 40: "hex_40", 64: "hex_64"}.get(len(s), "hex_other")


def mask(s):
    return f"{s[:4]}...(len {len(s)})"


def is_base64_candidate(s):
    return any(c.isupper() for c in s) and any(c.islower() for c in s) and any(c.isdigit() for c in s)


def scan_text(text):
    """-> {klass: [fragmen mentah]} untuk kelas yang cocok. 'hex_long' dipecah menurut panjang."""
    out = {}
    for name, rx in CLASSES.items():
        hits = rx.findall(text) if rx.groups == 0 else [m.group(0) for m in rx.finditer(text)]
        if name == "base64_like":
            hits = [h for h in hits if is_base64_candidate(h)]
        if not hits:
            continue
        if name == "hex_long":
            for h in hits:
                out.setdefault(hex_subclass(h), []).append(h)
        else:
            out[name] = hits
    return out


def read_jsonl(path, key=None):
    rows = []
    for ln, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{Path(path).name}: baris {ln}: JSON tidak valid ({e.msg})") from None
        if key is not None:
            if not isinstance(obj, dict) or not isinstance(obj.get(key), str):
                raise ValueError(f"{Path(path).name}: baris {ln}: field '{key}' (str) tidak ada")
        rows.append(obj)
    return rows


def display(klass, frag):
    f = frag if klass in SHOW_FULL else mask(frag)
    return f[:MAX_FRAGMENT]


def scan_dir(directory, prefix):
    d = Path(directory)
    counts = Counter()
    examples = {}
    total = Counter()
    for split in SPLITS:
        tp, mp = d / f"{prefix}cyber_{split}.jsonl", d / f"{prefix}cyber_meta_{split}.jsonl"
        for p in (tp, mp):
            if not p.is_file():
                raise FileNotFoundError(f"tidak ada: {p}")
        docs, meta = read_jsonl(tp, "text"), read_jsonl(mp)
        if len(docs) != len(meta):
            raise ValueError(f"{split}: {len(docs)} dokumen tetapi {len(meta)} baris sidecar")
        for doc, m in zip(docs, meta):
            kind = str(m.get("kind", "?"))
            total[(kind, split)] += 1
            for klass, frags in scan_text(doc["text"]).items():
                counts[(klass, kind, split)] += 1
                ex = examples.setdefault(klass, [])
                if len(ex) < MAX_IDS_PER_CLASS:
                    ex.append({"id": str(m.get("id", "?")), "split": split,
                               "fragments": [display(klass, f) for f in frags[:MAX_HITS_PER_DOC]]})
    classes = {}
    for (klass, kind, split), n in sorted(counts.items()):
        classes.setdefault(klass, {"documents": 0, "by_kind_split": {}})
        classes[klass]["documents"] += n
        classes[klass]["by_kind_split"][f"{kind}:{split}"] = n
    for klass, ex in examples.items():
        classes[klass]["examples"] = ex
    return {"tool": {"name": "scan_content_hygiene", "version": __version__},
            "directory_files": f"{prefix}cyber_{{train,eval}}.jsonl + {prefix}cyber_meta_{{train,eval}}.jsonl",
            "documents": {f"{k}:{s}": n for (k, s), n in sorted(total.items())},
            "classes_scanned": sorted(set(CLASSES) - {"hex_long"} | {"hex_32", "hex_40", "hex_64", "hex_other"}),
            "classes_with_hits": classes,
            "reading": "Heuristic patterns: a match is not proof of a real secret and no match is not proof of none."}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--prefix", default="trackb_")
    ap.add_argument("--out", type=Path, help="tulis JSON ke berkas ini (menolak menimpa)")
    a = ap.parse_args(argv)
    if a.out and a.out.exists():
        print(f"GALAT: sudah ada: {a.out}", file=sys.stderr)
        return 2
    try:
        res = scan_dir(a.dir, a.prefix)
    except (ValueError, FileNotFoundError) as e:
        print(f"GALAT: {e}", file=sys.stderr)
        return 2
    text = json.dumps(res, indent=1, ensure_ascii=False, sort_keys=True)
    if a.out:
        with open(a.out, "x", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
