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

## D3 Base model for Track B - ACCEPTED 2026-11-30 as working base, revisable (owner's answer in session)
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
A repeat with a new prompt set and a truly blind sheet is optional; the objective measures already
agree in direction.

Decision (owner, 2026-11-30, answer to a direct question): option A, Qwen3-8B-Base as the working
base for Track B experiments, revisable. The question stated the trade-offs: training data not
disclosed, benchmark contamination not verifiable, larger than Olmo 3, no Track B training started
so switching later is cheap. Pinned revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4. Olmo 3 7B
(pin a81bae42db3975be1671e27b9c9a56da1a9f980f) stays as the comparison and as the control where
disclosed training data matters.

What this decision does NOT settle: (1) G2, the legal reading of the licence by a qualified person;
the Phase 1 gate element "licence of the chosen base read" stays NOT MET, and nothing is released
or redistributed on the strength of the model-card reading (INFERRED: Apache 2.0). (2) Evaluation
layers 3 and 5 on Qwen3-8B-Base are not run (layers 4 and 6 ran once on both candidates in step 5,
without separating them). (3) The claim that D5 (LoRA/SFT) handles cyber and Indonesian well on
this base is unmeasured.

Revisit if: G2 finds a licence problem; layer 3 or 5 shows a measured weakness that Olmo 3 does not
have; a stronger open candidate is evaluated (newer Qwen releases exist and were not evaluated); or
the owner weighs the transparency goal differently.

## D4 Compute plan - PROPOSED
Local hardware (PENDING: owner to state RAM/GPU/VRAM) plus Kaggle when
needed. Kaggle limits NOT VERIFIED (see ROADMAP). Record GPU hours per run
(R10).

## D5 Adaptation method - PROPOSED
LoRA/SFT first; continued pretraining only if a measured gap justifies it.

## D6 Agent autonomy - PROPOSED
Stages 0-3; no stage without written human approval. Policy gate lives in
code outside the model; model output returns to the model as data (R9, S6).

## D9 Code licence - PROPOSED (recorded from the owner's statement of 2026-12-02)
The project code is under the Apache License 2.0 (`LICENSE`; `NOTICE` holds only the project copyright
line). The owner stated this in session on 2026-12-02. THREAT_MODEL.md already cited D9 as REPORTED, but
the date and place of the original decision were not recorded, and the owner has not yet written ACCEPTED
with a date. This entry does not cover the licence of the weights (D10), the licences of the training data
(LEGAL_QUESTIONS Q2) or any legal reading (G2).

## D10 Weights licence and release - PROPOSED, no decision yet (owner's statement of 2026-12-02)
Facts: no weights are published; they are private (MODEL_CARD, "License"). The licence of the weights is
undecided.
Owner's stated intent (not a decision): the long-term vision is open source, possibly on Hugging Face. If
the weights are released, the owner would consider limited (gated) access because the model focuses on cyber
security, which matches THREAT_MODEL S5 (no public weights by default; if shared: gated access, a written
usage policy and a record of who received what).
Still open: whether to publish at all, under which licence, and for which audience. The reader's answers to
LEGAL_QUESTIONS Q1, Q3, Q7, Q9 and Q11 depend on this decision (G2).
