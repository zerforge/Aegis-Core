"""Pemeriksa arm campuran Track B, read-only (DD5 dan kriteria DA-12 di docs/DATA_DESIGN_TRACK_B.md; v0.1.0).

Arm adalah kombinasi berkas bernama (mis. A1 = berkas MITRE/CWE + berkas kontras). Alat ini hanya MEMBACA berkas
dan mencetak satu laporan JSON ke stdout; tidak ada berkas yang ditulis atau diubah, tidak ada jaringan, tidak
menjalankan generator. Untuk tiap arm dilaporkan: jumlah pasangan, sha256 tiap berkas, porsi tiap berkas, jumlah
prompt unik dalam arm (dan duplikat/konflik), prompt yang sama di dua berkas arm, dan tumpang tindih prompt dengan
berkas eval.

Aturan baca (sama dengan train_qlora_sft.load_pairs): baris kosong dilewati; `response` harus str tak kosong;
`prompt` harus berbentuk render_prompt() Track A dan instruksinya dipulihkan dengan train_qlora_sft.recover_instruction.
Berkas arm harus berisi baris dengan TEPAT tiga kunci (kind, prompt, response; F5/DA-6). Berkas eval boleh berisi
prompt mentah (kunci `prompt`, atau `question` untuk MCQ) atau prompt berbentuk render_prompt() (dipulihkan);
keduanya dibandingkan sebagai instruksi.

Cek keras per arm: prompts_unique (prompt persis unik dalam arm; berkas dengan pengulangan baris gagal di sini, DD4),
rows_three_keys, no_eval_overlap (nol instruksi arm yang sama dengan instruksi eval setelah normalisasi: huruf kecil,
spasi dirapatkan) dan, bila diberi --expect, expected_pairs. Batas: hanya kecocokan verbatim (setelah normalisasi);
parafrasa dan data pelatihan model dasar tidak terdeteksi. Cek ini tidak membuktikan isi data benar.

Kode keluar: 0 semua cek lulus; 1 ada cek gagal; 2 masukan/argumen tidak valid atau berkas tidak terbaca.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_qlora_sft import recover_instruction  # noqa: E402

__version__ = "0.1.0"

TOOL_NAME = "check_arms"
ARM_KEYS = frozenset({"kind", "prompt", "response"})
NAME_RE = re.compile(r"\A[A-Za-z0-9_-]{1,32}\Z")
MAX_EXAMPLES = 5
LIMITS = (
    "verbatim overlap only, after normalisation (lower case, whitespace collapsed); paraphrase is not detected",
    "training data of the base model is undisclosed (F11) and is not covered",
    "the checks show how the files are composed, not that their content is right",
)


class InputError(Exception):
    """Masukan tidak valid; main() mengubahnya menjadi kode keluar 2."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize(text):
    return " ".join(text.split()).casefold()


def read_jsonl(path):
    """Daftar (nomor_baris, objek); baris kosong dilewati; kesalahan menyebut berkas:baris."""
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise InputError(f"{path}: tidak terbaca: {e}") from e
    rows = []
    for ln, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError as e:
            raise InputError(f"{path}:{ln}: bukan JSON: {e}") from e
        if not isinstance(obj, dict):
            raise InputError(f"{path}:{ln}: baris bukan objek JSON")
        rows.append((ln, obj))
    if not rows:
        raise InputError(f"{path}: tidak ada baris")
    return rows


def load_arm_file(path):
    rows = []
    for ln, obj in read_jsonl(path):
        resp = obj.get("response")
        if not isinstance(resp, str) or not resp.strip():
            raise InputError(f"{path}:{ln}: response kosong atau bukan str")
        try:
            ins = recover_instruction(obj.get("prompt"))
        except ValueError as e:
            raise InputError(f"{path}:{ln}: {e}") from e
        kind = obj.get("kind")
        rows.append({"line": ln, "instruction": ins, "response": resp,
                     "kind": kind if isinstance(kind, str) else "",
                     "three_keys": set(obj) == ARM_KEYS})
    return rows


def load_eval_file(path):
    rows, rendered = [], 0
    for ln, obj in read_jsonl(path):
        value = obj.get("prompt")
        if value is None:
            value = obj.get("question")
        if not isinstance(value, str) or not value.strip():
            raise InputError(f"{path}:{ln}: tidak ada `prompt` atau `question` berupa str tak kosong")
        try:
            value = recover_instruction(value)
            rendered += 1
        except ValueError:
            pass  # prompt mentah
        rows.append({"line": ln, "instruction": value})
    return rows, rendered


def parse_arm(spec):
    name, sep, files = spec.partition("=")
    paths = [p for p in files.split(",") if p] if sep else []
    if not NAME_RE.match(name) or not paths:
        raise InputError(f"--arm harus berbentuk NAMA=berkas[,berkas...] dengan NAMA [A-Za-z0-9_-]: {spec!r}")
    if len(set(paths)) != len(paths):
        raise InputError(f"--arm {name}: berkas yang sama disebut dua kali")
    return name, paths


def parse_expect(spec):
    name, sep, count = spec.partition("=")
    if not sep or not count.isdigit():
        raise InputError(f"--expect harus berbentuk NAMA=jumlah (bilangan bulat tak negatif): {spec!r}")
    return name, int(count)


def analyse_arm(name, paths, files, eval_index, expected):
    per_file, kinds = {}, {}
    seen_exact, first_line = {}, {}
    pairs = three_keys_ok = 0
    shared_between = {}
    conflicts = set()
    for path in paths:
        rows = files[path]
        per_file[path] = {"pairs": len(rows)}
        for r in rows:
            pairs += 1
            three_keys_ok += r["three_keys"]
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
            ins = r["instruction"]
            if ins in seen_exact:
                owner_path, owner_resp = seen_exact[ins]
                if owner_path != path:
                    key = f"{owner_path} | {path}"
                    shared_between[key] = shared_between.get(key, 0) + 1
                if owner_resp != r["response"]:
                    conflicts.add(ins)
            else:
                seen_exact[ins] = (path, r["response"])
                first_line[ins] = (path, r["line"])
    for path in paths:
        per_file[path]["share_percent"] = round(100.0 * per_file[path]["pairs"] / pairs, 1)
    norm_arm = {}
    for ins, loc in first_line.items():
        norm_arm.setdefault(normalize(ins), loc)
    overlap = {}
    for epath, (exact_set, norm_map) in eval_index.items():
        exact_hits = [ins for ins in seen_exact if ins in exact_set]
        norm_hits = [n for n in norm_arm if n in norm_map]
        examples = [{"arm_file": norm_arm[n][0], "arm_line": norm_arm[n][1], "eval_line": norm_map[n]}
                    for n in norm_hits[:MAX_EXAMPLES]]
        overlap[epath] = {"exact": len(exact_hits), "normalized": len(norm_hits), "examples": examples}
    checks = {
        "prompts_unique": len(seen_exact) == pairs,
        "rows_three_keys": three_keys_ok == pairs,
        "no_eval_overlap": all(o["normalized"] == 0 for o in overlap.values()),
    }
    if expected is not None:
        checks["expected_pairs"] = pairs == expected
    report = {
        "files": paths, "pairs": pairs, "per_file": per_file, "kinds": dict(sorted(kinds.items())),
        "distinct_prompts_exact": len(seen_exact), "distinct_prompts_normalized": len(norm_arm),
        "duplicate_prompt_rows": pairs - len(seen_exact), "conflicting_prompts": len(conflicts),
        "prompts_shared_between_files": shared_between, "eval_overlap": overlap,
        "expected_pairs": expected, "checks": checks,
    }
    return report


def build_report(arm_specs, eval_paths, expect_specs):
    arms = dict(parse_arm(s) for s in arm_specs)
    if len(arms) != len(arm_specs):
        raise InputError("nama arm dipakai dua kali")
    expect = dict(parse_expect(s) for s in expect_specs)
    if len(expect) != len(expect_specs):
        raise InputError("--expect untuk arm yang sama dua kali")
    unknown = sorted(set(expect) - set(arms))
    if unknown:
        raise InputError(f"--expect untuk arm yang tidak ada: {', '.join(unknown)}")
    if len(set(eval_paths)) != len(eval_paths):
        raise InputError("berkas eval yang sama disebut dua kali")
    arm_paths = sorted({p for paths in arms.values() for p in paths})
    clash = sorted(set(arm_paths) & set(eval_paths))
    if clash:
        raise InputError(f"berkas dipakai sebagai arm dan sebagai eval: {', '.join(clash)}")
    files = {p: load_arm_file(p) for p in arm_paths}
    evals, eval_index = {}, {}
    for p in eval_paths:
        rows, rendered = load_eval_file(p)
        exact_set = {r["instruction"] for r in rows}
        norm_map = {}
        for r in rows:
            norm_map.setdefault(normalize(r["instruction"]), r["line"])
        eval_index[p] = (exact_set, norm_map)
        evals[p] = {"prompts": len(rows), "rendered_form": rendered, "raw_form": len(rows) - rendered}
    file_info = {}
    for p in arm_paths + list(eval_paths):
        path = Path(p)
        file_info[p] = {"bytes": path.stat().st_size, "rows": len(files[p]) if p in files else evals[p]["prompts"],
                        "sha256": sha256_file(path)}
    arm_reports = {n: analyse_arm(n, paths, files, eval_index, expect.get(n)) for n, paths in arms.items()}
    failed = [f"{n}.{c}" for n, r in arm_reports.items() for c, ok in r["checks"].items() if not ok]
    return {
        "tool": {"name": TOOL_NAME, "version": __version__, "script_sha256": sha256_file(Path(__file__))},
        "arguments": {"arm": list(arm_specs), "eval": list(eval_paths), "expect": list(expect_specs)},
        "files": file_info, "evals": evals, "arms": arm_reports,
        "failed_checks": failed, "status": "OK" if not failed else "FAILED", "limits": list(LIMITS),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Periksa arm campuran Track B (read-only, laporan JSON ke stdout).")
    ap.add_argument("--arm", action="append", default=[], metavar="NAMA=berkas[,berkas...]",
                    help="satu arm = daftar berkas JSONL pasangan; boleh diulang")
    ap.add_argument("--eval", action="append", default=[], metavar="BERKAS", dest="evals",
                    help="berkas eval (kunci prompt atau question); boleh diulang")
    ap.add_argument("--expect", action="append", default=[], metavar="NAMA=jumlah",
                    help="jumlah pasangan yang diharapkan untuk sebuah arm; boleh diulang")
    ap.add_argument("--version", action="version", version=f"{TOOL_NAME} {__version__}")
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return 0 if e.code in (0, None) else 2
    try:
        if not a.arm:
            raise InputError("butuh minimal satu --arm")
        if not a.evals:
            raise InputError("butuh minimal satu --eval")
        report = build_report(a.arm, a.evals, a.expect)
    except InputError as e:
        print(f"GALAT: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "OK" else 1


if __name__ == "__main__":
    sys.exit(main())
