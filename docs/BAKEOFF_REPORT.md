# Base-model bake-off report (Phase 1) - DRAFT

Status: DRAFT for the owner. It records evidence and its limits. It does NOT decide D3 (that is the
owner's decision, see DECISIONS.md) and it does NOT claim the Phase 1 gate is met (see "Gate status").
Evidence labels: VERIFIED (printed by a run or read from a file), INFERRED, HYPOTHESIS.
Details, commands and caveats per step are in docs/EXPERIMENTS.md; this page is the summary.

## Candidates

| | Olmo-3-1025-7B | Qwen3-8B-Base |
|---|---|---|
| pinned revision | a81bae42db3975be1671e27b9c9a56da1a9f980f | 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 |
| licence (model card, 2026-11-28; NOT a legal reading) | Apache 2.0 | Apache 2.0 |
| size | 7B | 8.2B (6.95B non-embedding) |
| context | 65,536 | 32,768 |
| training data | Dolma 3, disclosed | 36T tokens, 119 languages, not disclosed |

Both were loaded with `--revision` set to the pin (`commit_hash_source` = `pinned_arg` in every run
JSON), fp16 on Kaggle T4 x2, `trust_remote_code` off. Qwen3-8B-Base is about 17% larger than
Olmo 3 (8.2B vs 7B), so part of any gap may be size, not recipe (INFERRED; not separable here).

## Results (one run per cell; Kaggle T4 x2)

| step | measure | Olmo 3 | Qwen3 | reading |
|---|---|---|---|---|
| 1 | bits per byte, cyber (MITRE/CWE eval) | 0.6438 | 0.6044 | Qwen lower by 6.1% |
| 1 | bits per byte, English | 0.6911 | 0.6667 | Qwen lower by 3.5% |
| 1 | bits per byte, Indonesian | 1.0532 | 0.7545 | Qwen lower by 28.4% (fluency, not knowledge, see step 3) |
| 2 | CTI-MCQ, 4-shot, 500 questions | 73.8% | 73.6% | tie |
| 2 | CyberMetric-500, 4-shot | 86.3% | 93.3% | Qwen ahead, 95% intervals do not overlap |
| 3 | project Indonesian MCQ, 56 items | 98.2% | 100% | both at ceiling |
| 3 | project English twin, 56 items | 100% | 100% | both at ceiling |
| 4 | repeated-trigram prompts (ratio < 0.8), 20 prompts | 9 (fp16), 8 (bf16) | 1 | Qwen far fewer loops |
| 4 | English switch after an Indonesian answer | 3 | 0 | heuristic, crude |
| 4 | owner review of generations | | 17 of 20 prompts clearly better | NOT blind, one rater, owner-reported |

No measure so far favours Olmo 3 beyond noise (VERIFIED for the rows above). Step 4 controls:
Olmo 3 in bf16 shows the same failures as in fp16 (11 of 20 texts identical), and neither tokenizer
adds a leading token, so the prompts were fed identically (VERIFIED).

## What the evidence does not show

- The MCQ sets cannot separate the models on basic knowledge (step 3 is at ceiling; step 2 is
  English and partly third-party). The 28% Indonesian gap is a likelihood/fluency gap.
- Contamination cannot be checked for Qwen3: its training data is not disclosed, so a higher
  CyberMetric score may partly reflect exposure to public benchmark text (HYPOTHESIS; the ROADMAP
  contamination warning applies). Olmo 3's data is disclosed, so a check is possible there.
- Generation: 20 prompts, greedy, 100 tokens, base models (no chat template), prompts written by a
  language model, the human review was not blind. The size of the gap is not measured; the
  direction is supported by the automatic heuristics. Qwen3 also has failures (a loop, a wrong
  concept, format drift), so it is not reliable, only better here.
- Single runs, no repeated sampling, no seeds varied. Not run on either candidate: execution/CTF
  tasks and privacy/contamination on the candidates (ROADMAP layers 3 and 5). Layers 4 (refusal)
  and 6 (confabulation) were run once as baselines (EXPERIMENTS.md, step 5) and do not separate
  the candidates.
- CyberMetric has no stated licence and CTIBench is CC BY-NC-SA 4.0: internal evaluation only,
  never committed (G2 pending).

## Gate status (ROADMAP, Phase 1)

| gate element | status |
|---|---|
| eval suite (6 layers) runs end to end | NOT MET: layers 1-2 partly covered on the candidates (bits per byte, MCQ, a generation check); layers 4 and 6 run once as baselines (no separation of the candidates); layers 3 and 5 not run |
| bake-off report | this DRAFT |
| licence of the chosen base read | NOT MET: model-card reading only; legal read by a qualified person pending (G2) |
| D3 decided | MET as a revisable working base: ACCEPTED 2026-11-30 (owner's answer in session; see DECISIONS.md). G2 and layers 3 and 5 remain open |

Phase 1 stays IN PROGRESS.

## Options for D3 (assistant's analysis; the choice is the owner's)

| option | for | against |
|---|---|---|
| A. Qwen3-8B-Base as working base | best on every measure so far; much better Indonesian generation (D1 needs it) | training data undisclosed (transparency goal); benchmark contamination unverifiable; larger |
| B. Olmo 3 7B as working base | disclosed data (Dolma 3); matches the transparency goal; longer context | weaker in Indonesian likelihood and generation here; whether LoRA/SFT (D5) closes this is unmeasured (HYPOTHESIS) |
| C. Defer | no commitment before layers 3 and 5 and G2 | delays Phase 2-3 planning; Phase 2 (data and licences) probably does not depend on D3 (INFERRED) |

Assistant's recommendation (INFERRED): the evidence favours A as a working base for experiments;
since no Track B training has started (ROADMAP: none before the Phase 1 gate), switching later is
cheap, so A as "working base, revisable" is low-risk. The transparency trade-off weighs on A and is
a values question the owner must answer. Phase 2 can start under C.

## Open items before the gate

1. D3 decision by the owner. 2. G2: legal reading of both licences (and of the two benchmarks'
terms). 3. Evaluation layers 3 and 5 on the chosen base (not yet on any candidate); layers 4 and 6 were run
as baselines on both candidates. 4. Optional: repeat
the generation review with a new prompt set and a blind sheet (tooling exists:
scripts/make_blind_review.py, scripts/score_blind_review.py). 5. Optional: Qwen3 in bf16 control.

Reproduce: docs/KAGGLE_RUNBOOK.md, steps 1 to 4.
