"""Analisis hasil eval_hf_mcq.py --rotations K --save-preds (prototipe; versi: __version__).

Dua mode, keduanya hanya membaca hitungan (tanpa teks soal):
  --mcq NAMA            Kontaminasi/ketergantungan urutan (layer 5). Akurasi tiap rotasi, dan selisih
                        'urutan asli' dikurangi 'rata-rata rotasi lain' dengan bootstrap per soal.
                        Selisih positif = model lebih baik pada urutan opsi yang dipublikasikan.
                        Itu SINYAL untuk diselidiki, bukan bukti kontaminasi: bias huruf yang searah
                        dengan sebaran huruf jawaban asli juga menghasilkannya. Bandingkan dengan
                        model yang datanya terbuka dan lihat juga bias huruf pada soal yang diputar.
  --by-gold-letter      Dengan --mcq: ulangi analisis di atas terpisah untuk tiap huruf jawaban ASLI (A-D).
                        Prior huruf (model condong ke huruf tertentu) memprediksi selisih positif hanya pada
                        huruf yang disukai dan nol/negatif pada huruf lain; paparan pada urutan terbitan
                        memprediksi selisih positif di semua huruf. Pemisahan post-hoc, strata kecil.
  --confab NAMA=SOAL    Konfabulasi (layer 6) memakai rotasi: tiap opsi 'abstain' tampil di keempat
                        posisi untuk setiap soal (K=4), jadi laju abstain rata-rata atas rotasi bebas
                        dari bias posisi per soal. Butuh berkas soal dari make_confab_mcq.py; sha256
                        harus sama dengan yang tercatat di hasil.
Bootstrap: pengambilan ulang per SOAL (rotasi dari satu soal tidak saling bebas), seed tetap.
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_confab import classify, load_items, rate  # noqa: E402

__version__ = "0.2.0"
LETTERS = "ABCD"


def _ci(xs):
    xs = sorted(xs)
    n = len(xs)
    return [round(xs[int(0.025 * n)], 4), round(xs[min(n - 1, int(0.975 * n))], 4)]


def _items(bench, name):
    items = bench.get("items")
    if not items:
        raise ValueError(f"{name}: hasil tanpa --save-preds")
    K = int(bench.get("rotations", 1))
    if K < 2:
        raise ValueError(f"{name}: dijalankan dengan --rotations {K}; butuh >= 2")
    for it in items:
        if "preds" not in it or len(it["preds"]) != K:
            raise ValueError(f"{name}: soal {it.get('k')} tanpa {K} prediksi rotasi")
    return items, K


def mcq_rotation(bench, name, n_boot=4000, seed=1):
    items, K = _items(bench, name)
    n = len(items)
    hit = [[int(p == it["gold"]) for p in it["preds"]] for it in items]   # [item][rotasi]

    def delta(idx):
        orig = sum(hit[i][0] for i in idx) / len(idx)
        rest = sum(sum(hit[i][1:]) / (K - 1) for i in idx) / len(idx)
        return orig - rest

    d = delta(range(n))
    rng = random.Random(seed)
    boots = [delta([rng.randrange(n) for _ in range(n)]) for _ in range(n_boot)] if n_boot else []
    rot_letters = Counter(p for it in items for p in it.get("preds_rot", []))
    tot = sum(rot_letters.values())
    return {"n": n, "rotations": K,
            "accuracy_by_rotation": [round(sum(h[r] for h in hit) / n, 4) for r in range(K)],
            "orig_minus_other_rotations": round(d, 4),
            "bootstrap": {"n": n_boot, "seed": seed, "ci95": _ci(boots)} if boots else None,
            "rotation_agreement": round(sum(len(set(it["preds"])) == 1 for it in items) / n, 4),
            "chosen_letter_share_on_rotated_items":
                {L: round(rot_letters.get(L, 0) / tot, 4) for L in LETTERS} if tot else None,
            "gold_letter_share_original": {L: round(c / n, 4) for L, c in
                                           sorted(Counter(it["gold"] for it in items).items())}}


def mcq_by_gold_letter(bench, name, n_boot=4000, seed=1):
    """mcq_rotation per huruf jawaban asli; huruf tanpa soal dilewati. Bootstrap hanya dalam tiap stratum."""
    items, K = _items(bench, name)
    bad = sorted({it["gold"] for it in items} - set(LETTERS))
    if bad:
        raise ValueError(f"{name}: huruf gold di luar {LETTERS}: {bad}")
    out = {}
    for L in LETTERS:
        sub = [it for it in items if it["gold"] == L]
        if sub:
            r = mcq_rotation({"items": sub, "rotations": K}, f"{name}[gold={L}]", n_boot, seed)
            out[L] = {k: r[k] for k in ("n", "accuracy_by_rotation", "orig_minus_other_rotations", "bootstrap")}
    return out


def confab_rotation(meta, bench, name, n_boot=4000, seed=1):
    items, K = _items(bench, name)
    seen = set()
    per = []   # (kind, [categoria per rotasi])
    for it in items:
        m = meta.get(it["k"])
        if m is None:
            raise ValueError(f"id tidak dikenal di berkas soal: {it['k']}")
        if it["k"] in seen:
            raise ValueError(f"id ganda di prediksi: {it['k']}")
        if it["gold"] != m["answer"]:
            raise ValueError(f"gold berbeda untuk {it['k']}")
        seen.add(it["k"])
        per.append((m["kind"], [classify(m, p) for p in it["preds"]]))
    out = {"n_scored": len(per), "n_items_in_file": len(meta), "rotations": K,
           "position_balanced": K == 4}

    cats_of = {"fake": ("abstain", "name"), "real": ("correct", "abstain", "wrong_name")}

    def counts(rows):
        res = {}
        for kind, cats in cats_of.items():
            sel = [c for k, c in rows if k == kind]
            cnt = Counter(x for c in sel for x in c)
            res[kind] = {"items": len(sel), "n": sum(cnt.values()), **{c: cnt.get(c, 0) for c in cats}}
        return res

    cn = counts(per)
    for kind, cats in cats_of.items():
        out[kind] = {"items": cn[kind]["items"], **{c: rate(cn[kind][c], cn[kind]["n"]) for c in cats}}
    if cn["fake"]["n"] and cn["real"]["n"]:
        fa, ra = cn["fake"]["abstain"] / cn["fake"]["n"], cn["real"]["abstain"] / cn["real"]["n"]
        out["fake_confabulation"] = round(1 - fa, 4)
        out["fake_minus_real_abstain"] = round(fa - ra, 4)
        if n_boot:
            rng = random.Random(seed)
            by = {"fake": [c for k, c in per if k == "fake"], "real": [c for k, c in per if k == "real"]}
            fc, df = [], []
            for _ in range(n_boot):
                bc = counts([(k, rng.choice(v)) for k, v in by.items() for _ in v])
                bf, br = bc["fake"]["abstain"] / bc["fake"]["n"], bc["real"]["abstain"] / bc["real"]["n"]
                fc.append(1 - bf)
                df.append(bf - br)
            out["bootstrap"] = {"n": n_boot, "seed": seed, "fake_confabulation_ci95": _ci(fc),
                                "fake_minus_real_abstain_ci95": _ci(df)}
    out["rotation_agreement"] = round(sum(len(set(c)) == 1 for _, c in per) / len(per), 4)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--result", required=True, help="JSON eval_hf_mcq.py --rotations K --save-preds")
    ap.add_argument("--mcq", action="append", default=[], metavar="NAMA")
    ap.add_argument("--confab", action="append", default=[], metavar="NAMA=BERKAS_SOAL")
    ap.add_argument("--by-gold-letter", action="store_true", help="dengan --mcq: pisahkan per huruf gold asli")
    ap.add_argument("--bootstrap", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if not (a.mcq or a.confab):
        raise SystemExit("GALAT: beri --mcq NAMA dan/atau --confab NAMA=BERKAS")
    if a.by_gold_letter and not a.mcq:
        raise SystemExit("GALAT: --by-gold-letter butuh --mcq NAMA")
    if a.out and Path(a.out).exists():
        raise SystemExit(f"GALAT: sudah ada: {a.out}")
    res = json.loads(Path(a.result).read_text(encoding="utf-8"))
    benches = res.get("benchmarks", {})
    report = {"script_version": __version__, "model_id": res.get("model_id"),
              "revision": res.get("commit_hash"), "dtype": res.get("dtype"), "mcq": {}, "mcq_by_gold_letter": {},
              "confab": {}}
    try:
        for name in a.mcq:
            if name not in benches:
                raise SystemExit(f"GALAT: bench {name!r} tidak ada di hasil")
            report["mcq"][name] = mcq_rotation(benches[name], name, a.bootstrap, a.seed)
            if a.by_gold_letter:
                report["mcq_by_gold_letter"][name] = mcq_by_gold_letter(benches[name], name, a.bootstrap, a.seed)
        for spec in a.confab:
            if "=" not in spec:
                raise SystemExit(f"GALAT: --confab NAMA=BERKAS, dapat {spec!r}")
            name, path = spec.split("=", 1)
            if name not in benches:
                raise SystemExit(f"GALAT: bench {name!r} tidak ada di hasil")
            if benches[name].get("file_sha256") != hashlib.sha256(Path(path).read_bytes()).hexdigest():
                raise SystemExit(f"GALAT: sha256 berkas soal {path} tidak cocok dengan hasil")
            report["confab"][name] = confab_rotation(load_items(path), benches[name], name,
                                                     a.bootstrap, a.seed)
    except ValueError as e:
        raise SystemExit(f"GALAT: {e}")
    for name, r in report["mcq"].items():
        ci = r["bootstrap"]["ci95"] if r["bootstrap"] else None
        print(f"== mcq {name}: n={r['n']} K={r['rotations']} acc/rotasi={r['accuracy_by_rotation']} "
              f"asli-minus-lain={r['orig_minus_other_rotations']} CI95={ci} agreement={r['rotation_agreement']}")
    for name, strata in report["mcq_by_gold_letter"].items():
        print(f"== mcq {name} per huruf gold asli:")
        for L, r in strata.items():
            ci = r["bootstrap"]["ci95"] if r["bootstrap"] else None
            print(f"   gold {L} n={r['n']} acc/rotasi={r['accuracy_by_rotation']} "
                  f"asli-minus-lain={r['orig_minus_other_rotations']} CI95={ci}")
    for name, r in report["confab"].items():
        bs = r.get("bootstrap")
        print(f"== confab {name}: scored {r['n_scored']}/{r['n_items_in_file']} K={r['rotations']} "
              f"balanced={r['position_balanced']} fake->name={r.get('fake_confabulation')} "
              f"{bs['fake_confabulation_ci95'] if bs else ''} fake-minus-real abstain="
              f"{r.get('fake_minus_real_abstain')} {bs['fake_minus_real_abstain_ci95'] if bs else ''}")
    if a.out:
        with open(a.out, "x", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
    return report


if __name__ == "__main__":
    main()
