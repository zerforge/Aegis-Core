# Decision log (ADR)

Rule: every entry is PROPOSED until the owner writes ACCEPTED with a date.
The assistant never records an acceptance on the owner's behalf.

## D1 Target language(s) - ACCEPTED 2026-11-25 (owner's answer in session)
English + Indonesian. Impact: data, eval sets, tokenizer. Risk (INFERRED): public
cyber benchmarks found so far (CTIBench, CyberMetric) are in English, so Indonesian
evaluation sets must be written by the project; see ROADMAP, Phase 1 inputs.

## D2 Red-team scope - ACCEPTED 2026-11-25 (owner's answer in session)
S1 as written (defensive/analytical use and support for authorised testing). Working
exploits and malware stay out of scope, and outside what the assistant will help build.

## D3 Base model for Track B - PROPOSED
Owner's stated preference (2026-11-25): Olmo 3 7B; Qwen3-8B-Base as comparison. The choice is
made by the Phase 1 bake-off, not by preference. Facts (Hugging Face cards, 2026-11-28): both
Apache 2.0. Step 1 result (docs/EXPERIMENTS.md, one run each): Qwen3-8B-Base has lower bits per
byte on all three corpora, by 28.4% on Indonesian, 6.1% on cyber text, 3.5% on English. Since D1
requires Indonesian, the evidence so far favours Qwen3-8B-Base as the working base for Phase 3.
Against it: its training data is not disclosed, while Olmo 3's is (project goal: transparency).
Step 2 result (docs/EXPERIMENTS.md, English multiple-choice, 4-shot, one run each): CTI-MCQ is a
tie (73.8% vs 73.6%, 500 questions); CyberMetric-500 favours Qwen3-8B-Base (93.3% vs 86.3%,
non-overlapping 95% intervals). No measure so far favours Olmo 3 beyond noise.
Step 3 result (project-written parallel Indonesian/English set, 56 test items, 4-shot): both models
are at ceiling (Olmo 3: 98.2% Indonesian, 100% English; Qwen3: 100% and 100%), so the set does not
separate them. Correction to the earlier reading: the 28% bits-per-byte gap in Indonesian reflects
text-prediction fluency; it is not evidence that Olmo 3 lacks basic Indonesian cyber knowledge.
Step 4 result (docs/EXPERIMENTS.md, 20 Indonesian prompts, greedy, 100 tokens): the owner's review
(NOT blind: the owner read the JSON files with model names visible; one rater) found Qwen3-8B-Base
clearly better on 17 of 20 prompts. The automatic heuristics agree in direction (repeated-trigram
prompts: Olmo 3 9 of 20, Qwen3 1 of 20; English switch after an Indonesian answer: Olmo 3 3, Qwen3 0).
Control: Olmo 3 in bf16 shows the same failures, so fp16 is not the cause on this set. Not
controlled: Qwen3 in bf16. Neither tokenizer adds a leading token, so both received the prompts the
same way; prepending `<|endoftext|>` was not tested.
Remaining before acceptance: a reading of both licences by a qualified person (G2) and the owner's
decision on the transparency trade-off. A repeat with a new prompt set and a truly blind sheet is
optional; the objective measures already agree in direction.

## D4 Compute plan - PROPOSED
Local hardware (PENDING: owner to state RAM/GPU/VRAM) plus Kaggle when
needed. Kaggle limits NOT VERIFIED (see ROADMAP). Record GPU hours per run
(R10).

## D5 Adaptation method - PROPOSED
LoRA/SFT first; continued pretraining only if a measured gap justifies it.

## D6 Agent autonomy - PROPOSED
Stages 0-3; no stage without written human approval. Policy gate lives in
code outside the model; model output returns to the model as data (R9, S6).
