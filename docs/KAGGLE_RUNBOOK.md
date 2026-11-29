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
