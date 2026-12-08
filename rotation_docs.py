"""Menambahkan catatan hasil rotasi ke docs/EXPERIMENTS.md dan Step 6 ke docs/KAGGLE_RUNBOOK.md (hanya menambah di akhir)."""
from pathlib import Path

EXP = Path("docs/EXPERIMENTS.md")
RUN = Path("docs/KAGGLE_RUNBOOK.md")

EXP_TEXT = """
## Phase 1, layer 5 signal: option-order rotation on CTI-MCQ and CyberMetric-500 (2026-12-01, Kaggle T4 x2)

Purpose: (1) test the new rotation path of `scripts/eval_hf_mcq.py` 0.5.0 on real models; (2) get a
position-balanced accuracy and an order-sensitivity measure for both candidate bases; (3) a first
contamination-related signal for layer 5. Same 4-shot method, same subsets as step 2 (CTI-MCQ first 500
of 2,500 in sha256 order; CyberMetric-500, 496 test questions), fp16, pinned revisions (Olmo
`a81bae42...`, Qwen3 `49e3418f...`), `--rotations 4 --save-preds`, torch 2.11.0+cu130, transformers 5.24.1.
Each question is scored under four cyclic rotations of its option texts (every option text appears at every
letter once); predictions are mapped back to the original letters. Single run per model.

**Run facts (VERIFIED, from the result files).** Olmo 1,380.2 s and Qwen3 1,552.5 s for both benchmarks
(4.7x and 4.6x the step 2 times of 294.6 s and 339.8 s); peak memory 7.0 and 7.8 GB per GPU. `skipped_too_long` and `invalid_rows` are 0;
`letter_boundary` consistent for A-D in both runs; letter probability mass: mean 0.999 (Olmo) and 0.995-0.998
(Qwen3), minimum 0.846 (Qwen3 on CyberMetric), no prompt below 0.5. Kaggle quota counter: 04:07 / 30 h
about four minutes into the session, 05:17 / 30 h at the last reading before the session was stopped (not read after).
A smoke run (Qwen3, 40 CTI questions x 4 rotations, 57.5 s) came first. Result files (sha256):
`mcqrot_olmo3_7b.json` 6d082e6bae8c092ef2ecc8bdc42f63bf1893d56bf1bceb52cd68fa29b6efb909,
`mcqrot_qwen3_8b.json` e409d4b429fdb74178ee817dff9c9026a1a08fb42f8bbb71278e6e154a8eeb80;
benchmark file sha256 prefixes 11e0af8db2da (CTI-MCQ) and b0dcf5cb0b51 (CyberMetric).

**Wiring check against step 2 (VERIFIED).** Rotation 0 reproduces step 2 exactly: correct 369 / 368 of 500
(CTI-MCQ) and 428 / 463 of 496 (CyberMetric) for Olmo / Qwen3, and all predicted-letter counts equal the step 2
counts (CTI Olmo 81/177/191/51, Qwen3 81/156/189/74; CyberMetric Olmo 112/133/130/121, Qwen3 119/123/128/126).
The step 2 result files were not kept by the owner; the step 2 numbers recorded above (printed from the
notebook) were used for this check.

**Accuracy by rotation** (rotation 0 = published order; mean over four rotations = position-balanced accuracy;
agreement = share of questions with the same answer text chosen under all four rotations):

| | Olmo-3-1025-7B | Qwen3-8B-Base |
|---|---|---|
| CTI-MCQ, rotations 0/1/2/3 | 73.8 / 70.2 / 62.4 / 63.0 | 73.6 / 69.8 / 66.2 / 68.8 |
| CTI-MCQ, mean (agreement) | 67.4% (50.0%) | 69.6% (72.2%) |
| CyberMetric, rotations 0/1/2/3 | 86.3 / 87.7 / 84.9 / 86.1 | 93.3 / 92.1 / 92.5 / 91.9 |
| CyberMetric, mean (agreement) | 86.2% (80.4%) | 92.5% (91.5%) |

**Original order minus the other three rotations** (`scripts/analyze_rotation.py`, bootstrap over questions,
4,000 resamples, seed 1):

| | Olmo | Qwen3 |
|---|---|---|
| CTI-MCQ | +8.6 points (95% CI +5.5 to +11.9) | +5.3 points (+2.9 to +7.9) |
| CyberMetric | +0.1 points (-2.3 to +2.4) | +1.1 points (-0.4 to +2.6) |

**Paired comparison Qwen3 vs Olmo** (`scripts/compare_rotation.py`, same questions, bootstrap over questions,
4,000 resamples, seed 1; exact two-sided sign test on rotation 0):

| | mean over rotations, Qwen3 - Olmo | rotation 0: only Olmo right / only Qwen3 right (p) | gap difference Olmo - Qwen3 |
|---|---|---|---|
| CTI-MCQ | +2.3 points (-0.4 to +4.9) | 47 / 46 (p = 1) | +3.3 points (-0.6 to +7.2) |
| CyberMetric | +6.3 points (+4.1 to +8.5) | 9 / 44 (p = 1.2e-6) | -1.1 points (-3.8 to +1.7) |

Result file `cmp_olmo_vs_qwen.json` sha256 9a01bd75aa242fe9b3b3c0521e294fec5c861dff50d1532ed9f37b745d798a6c.

**Reading.**
- *Base choice (D3).* The step 2 reading holds under a paired, position-balanced analysis: Qwen3-8B-Base is
  clearly better on CyberMetric (+6.3 points, the interval excludes zero) and not distinguished from Olmo on
  CTI-MCQ (+2.3 points, the interval includes zero). This replaces the rough non-overlap criterion used in step 2
  (per-question predictions were not saved then). D3 is unchanged. Qwen3's answers also change less with option
  order (agreement 72% / 92% vs 50% / 80%).
- *Layer 5 signal (a signal to investigate, NOT evidence of contamination).* On CTI-MCQ both models are more
  accurate in the published option order than in the rotated orders, and the intervals exclude zero; on
  CyberMetric there is no such gap for either model. The size of the gap does not differ clearly between the
  models (difference +3.3 points, interval includes zero). Explanations this run cannot separate:
  (a) exposure to CTI-MCQ in its published order (training data or leakage); (b) a letter prior that happens to
  match CTI-MCQ's skewed gold letters (gold C 38%, B 33%, A 15%, D 14% in this subset; CyberMetric is uniform at
  25%); this is weakened but not excluded by the near-uniform chosen-letter shares both models show on
  CyberMetric (21-28% across rotations); (c) rotation breaking options that refer to other options by position or letter
  ("both A and B", "all of the above"), which lowers rotated accuracy for reasons unrelated to memorisation. (c)
  was NOT checked; it needs the option texts and can be done as a count on the local copy of the file.
- *Layer 5 status.* Partly covered by this order-sensitivity signal on two benchmarks; not closed (no data-side
  check, no privacy or memorisation test). Olmo's pretraining data is published, so a data-side check may be possible for
  Olmo only (not verified); it was not done. ROADMAP and BAKEOFF_REPORT wording on layers 3 and 5 is not changed by this entry.

**Limits.** One run per model, fp16, forced-choice letter logits; the same 500-question CTI subset and 496
CyberMetric questions as step 2; Qwen3 (8.2B) is larger than Olmo (7B); the paired test removes question
difficulty but not model size or other differences between the two models; the bootstrap resamples questions,
not runs. CTIBench is CC BY-NC-SA 4.0 and CyberMetric states no licence: the result files contain question ids
and letters only (no text), the benchmark files stay out of the repo.
"""

RUN_TEXT = """
# Step 6: option-order rotation (layers 5 and 6 diagnostics; `--rotations 4`)

Run on 2026-12-01 (see docs/EXPERIMENTS.md, "option-order rotation"). `scripts/eval_hf_mcq.py` 0.5.0
scores every question under K cyclic rotations of its option texts (`--rotations K`, default 1 = old
behaviour); with `--save-preds` the result JSON keeps per-question predictions in original letters (`preds`) and
in the rotated letters (`preds_rot`). Cost: about K times the single-rotation time (measured with K=4 and
`--limit 500` on two benchmarks: Olmo 1,380 s, Qwen3 1,552 s, T4 x2, fp16; 4.6-4.7x the K=1 times). Rotation 0 reproduces a run without
`--rotations` exactly (verified against step 2). A question is skipped if any of its rotations exceeds
`--max-len`.

Run a smoke test first (about one minute), then the full run, one process per model:

```python
# smoke test: 40 questions x 4 rotations
!python Aegis-Core/scripts/eval_hf_mcq.py --model-id Qwen/Qwen3-8B-Base --revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 \\
  --bench cti_mcq={cti} --shots 4 --limit 40 --rotations 4 --save-preds --show-first \\
  --out /kaggle/working/mcqrot_smoke_qwen3_8b.json
```

```python
MODELS = {"olmo3_7b": ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"),
          "qwen3_8b": ("Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4")}
for tag, (mid, rev) in MODELS.items():
    !python Aegis-Core/scripts/eval_hf_mcq.py --model-id {mid} --revision {rev} \\
      --bench cti_mcq={cti} --bench cybermetric500={cm[0]} --shots 4 --limit 500 --rotations 4 --save-preds \\
      --out /kaggle/working/mcqrot_{tag}.json
```

Before stopping the session: refresh the file panel, wait until BOTH result files are listed and the cell
has finished, download both, and check in the browser's download list that the file names are the full-run
names (not the smoke file). Stop the session with the power button (closing the tab does not stop it) and
record the quota counter (THREAT_MODEL R10).

Check the printed summary and the JSON: `rotations` is 4; `letter_boundary.consistent` is true;
`letter_prob_mass.mean` is close to 1 (a low value means the prompt format is wrong); `skipped_too_long` is 0.
Analysis needs no GPU (result files hold ids and letters only):

```bash
python scripts/analyze_rotation.py --result mcqrot_qwen3_8b.json --mcq cti_mcq --mcq cybermetric500 --out rot_qwen3_8b.json
python scripts/compare_rotation.py --a mcqrot_olmo3_7b.json --b mcqrot_qwen3_8b.json \\
  --bench cti_mcq --bench cybermetric500 --out cmp_olmo_vs_qwen.json
```

For the confabulation sets (layer 6) add `--confab NAME=confab_en.jsonl` to `analyze_rotation.py`; the item
file's sha256 must equal the one recorded in the result. Read "original minus other rotations" as a signal to
investigate, not as proof of contamination: a letter prior that matches the benchmark's gold letters, or options
that refer to other options by letter, also produce it.
"""

def append(path, anchor, text):
    s = path.read_text(encoding="utf-8")
    assert anchor in s, f"{path}: anchor not found: {anchor!r}"
    assert text.strip().splitlines()[0] not in s, f"{path}: already appended"
    if not s.endswith("\n"):
        s += "\n"
    return s + text

new = {EXP: append(EXP, "## Base-model bake-off, step 5", EXP_TEXT),
       RUN: append(RUN, "# Step 5: confabulation (layer 6)", RUN_TEXT)}
for p, s in new.items():
    p.write_text(s, encoding="utf-8")
    print("appended:", p)
