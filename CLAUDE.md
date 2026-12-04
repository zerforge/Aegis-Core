# Aegis-Core Project Context
Snapshot: 2026-12-04. Facts below are OBSERVED from README,
docs/EXPERIMENTS.md, or PRs unless labeled. Recheck against code.

## Identity
github.com/zerforge/Aegis-Core (not forks or copies).
Experimental LLM project: reproducible research, transparent
evaluation, safety-aware development. Apache-2.0 for source only.

## Layout (VERIFIED from repo page 2026-12-04)
model.py, tokenizer/, scripts/, tests/, evals/, docs/, DATA.md,
MODEL_CARD.md, README.md, NOTICE, LICENSE, requirements*.txt
Referenced docs: EXPERIMENTS, DECISIONS, ROADMAP,
BAKEOFF_REPORT, KAGGLE_RUNBOOK.

## Aegis-Nano
Decoder-only, pre-LayerNorm, PyTorch; SDPA causal attention;
GELU 4x; learned token and position embeddings; tied weights;
GPT-2-style residual init.
| config | L/H/width | context | vocab | params |
| default | 6/6/384 | 256 | 50304 placeholder | 30,036,864 |
| 17M runs | 6/6/384 | 256 | 16384 | 17,011,584 |
| Model B, instruct | 8/8/512 | 256 | 16384 | 33,694,208* |
*count recorded for Model B.
Read config from code or checkpoint; never assume it.

## Tokenizer
Byte-level BPE, 16384. Recorded sha256:
a31e3dcf2c889f7b44ced454e560676767fcba0e871fc9bb9c4c3cb017cf4153
Serialization internals: UNKNOWN.

## Scripts (named in records; check flags in code)
Train: train.py (CPU and CUDA/fp16, --resume, --sft)
Eval: evaluate_lm, eval_generation, eval_sft_loss,
eval_prompts, eval_hf_*
Data: sample_corpus, clean_f1, dedup_against_eval,
check_neardup, check_overlap, format_cyber_sft, prepare_*

## Setup and tests (README)
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt     # needs approval
python -m pytest -q
python -m pytest tests/test_model.py -v
Current test count: UNKNOWN. Recorded: README 153 (11-14),
PR#12 291 (11-30). CI: UNKNOWN.

## Data
Track A text: FineWeb-Edu and FineWeb-2, English/Indonesian.
data/ is git-ignored. sample_corpus may use the network even
when only planning.
Recorded issues:
- 6 English 9x training docs identical to independent eval docs
- 455 of 3821 Indonesian eval docs contain core gambling terms
  absent from filtered training data
- D-07: 8 of 281 eval prompts also in train, different answers;
  13 eval docs with response Jaccard >= 0.5
- format_cyber_sft --require-unique-prompts checks per file only
- D-06 v2 (IDs in titles): deferred to next data regeneration

## Reproducibility
CPU: a 2000-step rerun was bit-identical (that machine).
Resumed long runs: duplicated log steps matched or nearly;
bit identity with an uninterrupted run not shown.
GPU runs: bit identity not expected.

## Tracks and gates
Track A (INFERRED): from-scratch Aegis-Nano. Models are small
and not fluent.
Track B: QLoRA preparation on Qwen/Qwen3-8B-Base, revision
49e3418fbbbca6ecbdf9608b4d22e5a407081db4.
- 12-03 dry run: data path only
- 12-04 smoke 1: failed (two visible GPUs, DataParallel)
- 12-04 smoke 2: trainer built with CUDA_VISIBLE_DEVICES=0;
  no forward/backward, no training
- v0.1.2 one-GPU self-limit: tested with fake libraries only
- G2: not met. D11 does not allow forward/backward or training;
  that needs a new decision; training needs the Phase 1 gate
D3: acceptance INFERRED from PR#13 title; confirm in DECISIONS.
Phase 0: reported complete in PR#2.

## Safety results
PR#2 "40/40 unseen harmful prompts refused": UNVERIFIED.
Log for rc_v1: 66/66 held-out (shared sentence frames with
training), 7/10 separate refuse prompts, over-refusal 6/53
held-out benign. Marker detector, one seed. Not robustness.

## Source of truth
Current behavior: current code and executed tests.
Intended direction: explicit owner decisions.
Constraints: accepted decisions and governance.
Reported measurements: experiment records and artifacts.
README, PR text, reports: descriptive only.
Report conflicts, including code vs accepted decision.

## Before model, data, training, or eval work
Read docs/GOVERNANCE.md and relevant DECISIONS/ROADMAP entries.
