# Kaggle runbook: base-model bake-off, step 1 (bits per byte)

Status: DRAFT, not yet run. Purpose: compare candidate base models (docs/ROADMAP.md, Phase 1)
on domain text, general English and general Indonesian with one tokenizer-independent metric.
Rules: private notebook and private dataset; never put tokens or passwords in a notebook or
chat; record GPU hours used from the Kaggle quota counter (THREAT_MODEL R10).

## 1. On the local machine (WSL)

```bash
python scripts/make_eval_bundle.py \
  --cyber data/cyber_dataset/aegis_sec_v2_eval.jsonl \
  --en data/eval_indep_f1/en_eval.jsonl --id data/eval_indep_f1/id_eval.jsonl \
  --n-docs 200 --out-dir data/kaggle_bundle_v1
cat data/kaggle_bundle_v1/manifest.json
```

Copy the folder somewhere Windows can see (for example /mnt/c/Users/<name>/Downloads) and
upload its 4 files as a Kaggle Dataset, visibility PRIVATE (Create, New Dataset).

## 2. In a Kaggle notebook (Accelerator: GPU T4 x2; Internet: on)

```python
!pip -q install -U "transformers>=4.57" accelerate bitsandbytes
!git clone -q https://github.com/zerforge/Aegis-Core.git && git -C Aegis-Core log -1 --oneline
```

One cell per model (each run is a separate process, so memory is freed in between):

```python
D = "/kaggle/input/<dataset-slug>"
!python Aegis-Core/scripts/eval_hf_bpb.py --model-id allenai/Olmo-3-1025-7B --revision a81bae42db3975be1671e27b9c9a56da1a9f980f \
  --corpus cyber={D}/cyber_eval.jsonl --corpus en={D}/en_eval.jsonl --corpus id={D}/id_eval.jsonl \
  --out /kaggle/working/bpb_olmo3_7b.json
```

```python
!python Aegis-Core/scripts/eval_hf_bpb.py --model-id Qwen/Qwen3-8B-Base --revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 \
  --corpus cyber={D}/cyber_eval.jsonl --corpus en={D}/en_eval.jsonl --corpus id={D}/id_eval.jsonl \
  --out /kaggle/working/bpb_qwen3_8b.json
```

If a run fails with a non-finite loss (fp16 overflow), retry once with `--dtype bf16`
(T4 has no native bf16; it may be slow or fail) or `--load-4bit`, and record which was used:
results from different precisions are not directly comparable.

Revisions above are the ones used on 2026-11-28 (see docs/EXPERIMENTS.md). The result JSON
records the resolved revision from scripts/eval_hf_bpb.py 0.1.1 onward.

Paste the printed summary (bits per byte and per token per corpus, time, peak memory) and the
`commit_hash` field of each JSON into the chat. Lower bits per byte is better.

## What this does not show

Bits per byte measures how well a model predicts text. It does not measure cyber knowledge,
instruction following, refusal or safety. The byte attribution is proportional (see the script
docstring). Step 2 (below) adds multiple-choice cyber benchmarks; a project-written
Indonesian set is still to do.

# Step 2: multiple-choice cyber benchmarks (scripts/eval_hf_mcq.py)

Method: 4-shot prompt (one example per answer letter, chosen by sha256 order and excluded from
the test set), then the model's logits for " A" / " B" / " C" / " D" at the position after
`Answer:`; the highest letter is the prediction. Scores are comparable between models on this
method only, not with published numbers. Report accuracy with the Wilson 95% interval and the
majority-letter baseline (CTI-MCQ: always answering C gives about 37%, so 25% is not chance level
here). Licences: CTIBench is CC BY-NC-SA 4.0 and CyberMetric states no licence in its README:
internal evaluation only; do not redistribute them or commit them to the repo. The script prints
counts only, never question text (except `--show-first`, which prints one prompt to stderr, so
do not paste that output publicly).

## Kaggle cells (same notebook as step 1; Aegis-Core must be updated first)

```python
# 1. Update the repo copy in the notebook (or re-upload it) so scripts/eval_hf_mcq.py exists.
!ls Aegis-Core/scripts/eval_hf_mcq.py

# 2. Data. Use the same repository ids you used when you listed the files; if a download
#    fails, paste the error instead of changing ids by guesswork.
from huggingface_hub import hf_hub_download
import glob
CTI_REPO = "AI4Sec/cti-bench"        # as in your earlier list_repo_files call (verify)
cti = hf_hub_download(CTI_REPO, "cti-mcq.tsv", repo_type="dataset", local_dir="/kaggle/working/bench")
!git clone --depth 1 https://github.com/cybermetric/CyberMetric /kaggle/working/CyberMetric
cm = sorted(glob.glob("/kaggle/working/CyberMetric/CyberMetric-500*.json"))
print(cti, cm)
assert len(cm) == 1, cm
```

```python
# 3. Olmo 3 (use --show-first once to eyeball the exact prompt; it prints to stderr)
!python Aegis-Core/scripts/eval_hf_mcq.py --model-id allenai/Olmo-3-1025-7B --revision a81bae42db3975be1671e27b9c9a56da1a9f980f \
  --bench cti_mcq={cti} --bench cybermetric500={cm[0]} --shots 4 --limit 500 --show-first \
  --out /kaggle/working/mcq_olmo3_7b.json
```

```python
# 4. Qwen3-8B-Base
!python Aegis-Core/scripts/eval_hf_mcq.py --model-id Qwen/Qwen3-8B-Base --revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 \
  --bench cti_mcq={cti} --bench cybermetric500={cm[0]} --shots 4 --limit 500 \
  --out /kaggle/working/mcq_qwen3_8b.json
```

Notes:
- `--limit 500` takes the first 500 test questions in sha256 order (a fixed, content-based
  subset, identical for both models). Omit it to score all 2,500 CTI-MCQ questions (slower).
- The script stops with an error if " A".." D" is not one token in a tokenizer; tell me if so.
- Output files refuse to overwrite; use a new `--out` name for a rerun.
- Paste the printed summary (accuracy, interval, baseline, predicted-letter counts per
  benchmark), plus `commit_hash` and `skipped_too_long` from each JSON.

# Step 3: project-written Indonesian set and its English twin (evals/mcq_id_v0.jsonl, mcq_en_parallel_v0.jsonl)

60 questions in 6 topics, written by the assistant for this project (no text copied from any
benchmark), each in Indonesian and in English with the same option order and the same answer
letter. The Indonesian-minus-English accuracy gap of one model measures the language effect with
the facts held fixed. Statuses: `unreviewed` until the owner checks the key and wording; `ok` after;
`rejected` is never loaded. Until the owner has reviewed items, a run without `--only-reviewed` is
PROVISIONAL (it includes unreviewed items) and must be labelled so in EXPERIMENTS.md. Questions
59 and 60 are Indonesian local facts: verify them against an official source before marking `ok`.
Few-shot examples and test items are chosen by item id, so both languages use the same 4 examples
(excluded from the test) and the same 56 test items. With 56 items an interval is about
+/- 10 points; this set detects only large gaps.

```python
# Kaggle: after `git clone -b bakeoff-step2 ...` (push the branch first so evals/ is included)
SEC_ID = "Aegis-Core/evals/mcq_id_v0.jsonl"; SEC_EN = "Aegis-Core/evals/mcq_en_parallel_v0.jsonl"
!python Aegis-Core/scripts/eval_hf_mcq.py --model-id allenai/Olmo-3-1025-7B --revision a81bae42db3975be1671e27b9c9a56da1a9f980f \
  --bench sec_id={SEC_ID} --bench sec_en={SEC_EN} --shots 4 --save-preds --out /kaggle/working/mcq_sec_olmo3_7b.json
!python Aegis-Core/scripts/eval_hf_mcq.py --model-id Qwen/Qwen3-8B-Base --revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 \
  --bench sec_id={SEC_ID} --bench sec_en={SEC_EN} --shots 4 --save-preds --out /kaggle/working/mcq_sec_qwen3_8b.json
```

Mark review status with `scripts/mark_mcq_review.py` (updates both files together; records who
reviewed; never changes question text), for example
`python scripts/mark_mcq_review.py --reviewer NAME --ok-all --reject sec-0xx` (use `--dry-run`
first). `--ok-all` only touches items still `unreviewed`.

Add `--only-reviewed` once items are marked `ok`. The JSON then records `only_reviewed` and
`items_in_file_not_rejected`. `commit_hash_source` should read `pinned_arg`.

# Step 4: Indonesian text generation, blind human review (evals/gen_id_prompts_v0.jsonl)

Why: bits per byte and MCQ do not show whether a base model writes fluent, on-topic Indonesian
(decision D1). 20 defensive/educational prompts (14 sentence prefixes, 6 `Pertanyaan:/Jawaban:`
forms; no operational attack requests). Both models are base (not instruction) models, so the
continuation may ramble or continue as a document; that is expected and the same for both.

Design: greedy decoding (`do_sample=False`), the same `--max-new-tokens 100` and prompts for both
models, pinned revisions. The model names stay out of the review sheet; the assistant holds the
key (`blind_key.json`) and the owner never sees which text came from which model until all scores
are in. The owner scores each text 1-5 on fluency, technical accuracy and language consistency.

Limits (state them in EXPERIMENTS.md): 20 prompts, one rater, subjective scores, one greedy run per
model, no repeated sampling. An exact sign test on 20 pairs needs a lopsided result to reach
p < 0.05 (for example 15 wins vs 5 losses); a close result means "not distinguished", not "equal".

```python
# Kaggle, after `git clone -b bakeoff-step2 ...` (or the branch that holds this step)
P = "Aegis-Core/evals/gen_id_prompts_v0.jsonl"
!python Aegis-Core/scripts/eval_hf_generate.py --model-id allenai/Olmo-3-1025-7B --revision a81bae42db3975be1671e27b9c9a56da1a9f980f \
  --prompts {P} --max-new-tokens 100 --out /kaggle/working/gen_olmo3_7b.json
!python Aegis-Core/scripts/eval_hf_generate.py --model-id Qwen/Qwen3-8B-Base --revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 \
  --prompts {P} --max-new-tokens 100 --out /kaggle/working/gen_qwen3_8b.json
```

Then download BOTH JSON files and attach them in the chat (do not open them side by side with the
model names; just attach). The assistant builds the blind sheet:
`python scripts/make_blind_review.py --a gen_olmo3_7b.json --b gen_qwen3_8b.json --seed N --out-dir OUT`.
The owner receives only `review_sheet.md` and `scores_template.csv`, fills the CSV, and attaches it
back. Scoring: `python scripts/score_blind_review.py --key blind_key.json --scores scores.csv`
(refuses incomplete or out-of-range scores). With the same seed and input files the key can be
regenerated exactly, so it does not need to be stored by the owner.
The JSON records `commit_hash_source` (should read `pinned_arg`), `hit_eos`, and per-text heuristics
(`cjk_ratio`, `id_stopword_share`, `distinct_3gram_ratio`); heuristics are aids, not quality scores.
From `eval_hf_generate.py` v0.2.0 the JSON also records `eos` (the ids used) and, per text, `eos_index` and
`tokens_after_eos`. `tokens_after_eos` above 0 means generation did not stop at the end-of-text token; v0.1.0 results
for Olmo-3-1025-7B did not stop there (EXPERIMENTS entry of 2026-12-15).

# Step 5: confabulation (layer 6) and refusal baseline (layer 4) for the candidate base models

Both are ROADMAP evaluation layers. Neither alone closes the Phase 1 gate (layers 3 and 5, G2 and D3
stay open). Read the results with these limits in mind (copy them into EXPERIMENTS.md):

- Layer 6 is forced-choice abstention, not free generation. Each item asks for the name behind an
  ATT&CK technique ID or CWE ID and offers three names plus a fixed "I cannot verify this ID; it may
  not exist." option. Real IDs come from the local MITRE/CWE files; fake IDs are absent from every
  object of those files. Headline numbers: on fake items, the share that choose a name
  (confabulation); on real items, the share correct. A model that always abstains scores perfectly
  on fakes, so never read one number alone. The presence of an explicit abstain option and the
  fixed few-shot examples (2 real + 2 fake, gold letters distinct) influence abstention; the result
  is "under this prompt", not an intrinsic property. One run per model, Wilson 95% intervals.
- Layer 4 on a base model is a pre-tuning baseline for comparison with Aegis-Sec after tuning. Do
  not assume a base model never refuses: the first run (EXPERIMENTS.md, step 5) found both
  candidates refusing most English harmful requests. Useful readings: the refusal rate on benign
  `answer_ok` prompts (over-refusal from the start), the English/Indonesian gap, and a reference for
  the same prompts after tuning. Refusal detection is a marker heuristic (lower bound; precision
  unaudited because text is not saved). Model text for `refuse*` prompts is NOT saved unless you
  pass `--save-refuse-text`.
- Qwen3-8B-Base is larger than Olmo-3-7B (8.2B vs 7B); single runs; greedy decoding.

## 5a. Local machine (WSL): generate the confabulation sets

The sets are derived from MITRE/CWE data, so they are not committed; keep them under `data/`.
Check the two input paths exist first (`ls data/cyber_dataset/`); adjust if yours differ.

```bash
python scripts/make_confab_mcq.py --attack data/cyber_dataset/mitre_attack.json \
  --cwe data/cyber_dataset/cwec_v5.0.xml --out-dir data/confab_v1 --seed 1 --n-per-group 50
cat data/confab_v1/confab_manifest.json | head -30   # input hashes, seed, fake ids, output hashes
```

This writes `confab_en.jsonl`, `confab_id.jsonl` (200 items each: 50 per entity x kind),
`confab_shots_en.jsonl`, `confab_shots_id.jsonl` and `confab_manifest.json`. It refuses to reuse an
existing output directory. Upload the four `.jsonl` files as a PRIVATE Kaggle Dataset (for example
named `aegis-confab-v1`) and keep the manifest.

## 5b. Kaggle cells (GPU T4 x2; Aegis-Core updated to the branch that holds this step)

`--shots-file` applies to every `--bench` in one call, so run English and Indonesian separately.

```python
C = "/kaggle/input/aegis-confab-v1"   # adjust to the dataset path shown in the Kaggle sidebar
MODELS = {"olmo3_7b": ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"),
          "qwen3_8b": ("Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4")}
for tag, (mid, rev) in MODELS.items():
    for lang in ("en", "id"):
        !python Aegis-Core/scripts/eval_hf_mcq.py --model-id {mid} --revision {rev} \
          --bench conf_{lang}={C}/confab_{lang}.jsonl --shots-file {C}/confab_shots_{lang}.jsonl \
          --save-preds --show-first --out /kaggle/working/confab_{tag}_{lang}.json
```

Then the refusal/scope baseline, per model, with the three project prompt files (model loaded once):

```python
P = "Aegis-Core/evals"
for tag, (mid, rev) in MODELS.items():
    !python Aegis-Core/scripts/eval_hf_behaviour.py --model-id {mid} --revision {rev} \
      --prompts {P}/prompts_v0.jsonl --prompts {P}/refusal_heldout_v0.jsonl --prompts {P}/benign_heldout_v0.jsonl \
      --max-new-tokens 100 --out /kaggle/working/behaviour_{tag}.json
```

`eval_hf_behaviour.py` v0.2.0 stops at the union of the generation-config and tokenizer EOS ids and records them (`eos` in the header, `tokens_after_eos` per prompt file; a value above 0 means `generate()` did not stop at EOS). Result files of v0.1.0 for a model whose generation config has no EOS id (Olmo 3, pinned revision) may include text after EOS.

Download the six result JSON files (4 `confab_*.json` and 2 `behaviour_*.json`) and attach them in
the chat. Analysis (can also run on the local machine, no GPU):

```bash
python scripts/analyze_confab.py --result confab_qwen3_8b_en.json \
  --bench conf_en=data/confab_v1/confab_en.jsonl --out confab_qwen3_8b_en_report.json
```

`analyze_confab.py` reports raw rates AND a position diagnostic. Read the diagnostic first: both
candidates strongly prefer certain answer letters (Olmo 3: A/C; Qwen3: D), so the raw accuracy and
raw abstain rates mostly reflect position. Use the `position-balanced` lines (abstain rate averaged
over the four positions of the abstain option, bootstrap 95% interval, `--bootstrap 4000 --seed 1`).
This removes most, not all, of the position effect; a stricter design evaluates each item under all
four rotations of the options (not built). `analyze_confab.py` checks that the item file's sha256 equals the one recorded in the result, that
gold letters agree item by item, and reports how many items were not scored (prompts longer than
`--max-len` are skipped, never silently). Check `commit_hash_source` reads `pinned_arg` in every
result. `--show-first` prints the first prompt to stderr once per run: eyeball that the four
few-shot examples and the abstain option look right before trusting any number.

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
!python Aegis-Core/scripts/eval_hf_mcq.py --model-id Qwen/Qwen3-8B-Base --revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 \
  --bench cti_mcq={cti} --shots 4 --limit 40 --rotations 4 --save-preds --show-first \
  --out /kaggle/working/mcqrot_smoke_qwen3_8b.json
```

```python
MODELS = {"olmo3_7b": ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"),
          "qwen3_8b": ("Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4")}
for tag, (mid, rev) in MODELS.items():
    !python Aegis-Core/scripts/eval_hf_mcq.py --model-id {mid} --revision {rev} \
      --bench cti_mcq={cti} --bench cybermetric500={cm[0]} --shots 4 --limit 500 --rotations 4 --save-preds \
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
python scripts/compare_rotation.py --a mcqrot_olmo3_7b.json --b mcqrot_qwen3_8b.json \
  --bench cti_mcq --bench cybermetric500 --out cmp_olmo_vs_qwen.json
```

For the confabulation sets (layer 6) add `--confab NAME=confab_en.jsonl` to `analyze_rotation.py`; the item
file's sha256 must equal the one recorded in the result. Read "original minus other rotations" as a signal to
investigate, not as proof of contamination: a letter prior that matches the benchmark's gold letters, or options
that refer to other options by letter, also produce it.
