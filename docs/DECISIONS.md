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

## D9 Code licence - ACCEPTED (2026-12-03)
The project code is under the Apache License 2.0 (`LICENSE`; `NOTICE` holds only the project copyright
line). The owner stated this in session on 2026-12-02 and wrote "D9 ACCEPTED (2026-12-03)" in session on
2026-12-03. THREAT_MODEL.md cited D9 as REPORTED before this; the date and place of any earlier decision
were not recorded. This entry does not cover the licence of the weights (D10), the licences of the
training data (LEGAL_QUESTIONS Q2) or any legal reading (G2).

## D10 Weights licence and release - PROPOSED, no decision yet (owner's statement of 2026-12-02)
Facts: no weights are published; they are private (MODEL_CARD, "License"). The licence of the weights is
undecided.
Owner's stated intent (not a decision): the long-term vision is open source, possibly on Hugging Face. If
the weights are released, the owner would consider limited (gated) access because the model focuses on cyber
security, which matches THREAT_MODEL S5 (no public weights by default; if shared: gated access, a written
usage policy and a record of who received what).
Still open: whether to publish at all, under which licence, and for which audience. The reader's answers to
LEGAL_QUESTIONS Q1, Q3, Q7, Q9 and Q11 depend on this decision (G2).

## D11 Load-only smoke test of the QLoRA script before the Phase 1 gate - ACCEPTED (2026-12-03)
Proposal (assistant, 2026-12-03): a `--smoke` mode in scripts/train_qlora_sft.py that loads Qwen3-8B-Base (pinned
revision) in 4-bit on a Kaggle GPU, attaches LoRA, builds the trainer, checks one real batch and then stops.
Owner's answer in session on 2026-12-03: "saya mengikuti saran dari kamu dan saya setuju", given to a message that
listed two open items (the smoke mode and the wait for G2). This entry records only the smoke mode as accepted; the
assistant read the answer that way and the owner can correct it. G2 is unchanged.
Scope. Allowed: model load, LoRA wiring, trainer construction, one batch masking check, memory reading. Not
allowed under this decision: `trainer.train()`, any forward or backward pass, any optimiser step, saving an
adapter. A forward/backward pass or a few steps would need a new decision. The mode needs its own flag,
`--confirm-smoke-only-no-training`; the gate flag `--confirm-phase1-gate-cleared` does not enable it and
`--smoke` cannot train even when both are given (tests/test_train_qlora_sft.py).
Effect on the ROADMAP "Training rule": none. No Track B training is allowed before the Phase 1 gate. The smoke
run uses GPU hours (THREAT_MODEL R10) and downloads the base-model weights to the notebook; its result must be
recorded in docs/EXPERIMENTS.md.

## D12 Track B SFT data design: answers to the seven questions - ACCEPTED (2026-12-05)
Proposal (assistant, 2026-12-05): docs/DATA_DESIGN_TRACK_B.md (merged the same day, PR #29), section 7, seven
questions with a recommendation for each. Owner's answer in session on 2026-12-05: "ikuti rekomendas" (sic), given
to a message that listed the seven recommendations in a table. This entry records that the assistant read the answer
as accepting all seven recommendations; the owner can correct it. Recorded answers:
1. DD2: MITRE document titles take the form "{ATT&CK ID}: {name}" (the CWE form).
2. DD3: option A, groups of near-duplicate documents (word 5-gram Jaccard >= 0.5) move to the eval side as a whole;
   the v1 eval set stays as a comparison-only report.
3. DD5: arms A0 (MITRE/CWE only), A1 (A0 + contrast) and A2 (A0 + refusal + contrast), as file combinations. The
   owner fixes the thresholds before any run. They are NOT fixed yet.
4. DD6: English-only SFT first, with Indonesian behaviour measured on the existing Indonesian sets; a small reviewed
   Indonesian set only if a gap is measured; machine translation deferred until G2.
5. DD4: each unique pair is written once; no repetition inside the data files.
6. S8: recovering the upstream MITRE commit is deferred. No network action is authorised by this entry.
7. Naming: the new D-06 v2 files use the prefix `trackb_`; the v1 files stay unchanged.
Not settled by this entry: DD1 (new version, never an overwrite), DD7 (content hygiene counts), DD8 (provenance
manifest) and DD9 (evaluation freeze) were not asked as separate questions and stay PROPOSED, except where an
answer above states the same thing (item 7 covers the file prefix of DD1). The acceptance criteria DA-1 to DA-12 are
not met, no D-06 v2 data exists, and the design page stays a DRAFT as a whole. This entry does not allow training: the
ROADMAP "Training rule", the Phase 1 gate and G2 (Q6 first) are unchanged. The read-only diagnostic of step S1
(scripts/diag_mitre_ids.py) needs no further decision; building the data (S2 onward) needs the owner to run the
build and to answer the open items of the design page that are not listed here.

## D13 Track B SFT data: link policy for the first build and the text used for similarity - ACCEPTED (2026-12-06)
Proposal (assistant, 2026-12-05 and 2026-12-06): the DD7 item "links" of docs/DATA_DESIGN_TRACK_B.md with the measurements
of docs/EXPERIMENTS.md (entry S1b: link anatomy; entry S2: builder test run on both policies). Owner's answer in session on
2026-12-06: "saya setuju dengan saran kamu", given to a message that asked for (1) a yes or no on similarity computed on
link-stripped text, (2) the link policy A, B or C with a recommendation for B, and (3) the merge of the builder PR, and
that also stated the recommendation not to change the grouping rule. This entry records that the assistant read the answer
as accepting those recommendations (items 1 to 3 below); the owner can correct it. Recorded answers:
1. Link policy B for the first Track B build: `[text](target)` becomes `text` in the `trackb_` D-06 v2 files (MITRE and CWE
   documents). It is a working choice for the first build and is revisable. Effects measured (VERIFIED, entries S1b and S2):
   187,825 of 1,438,835 characters of the MITRE text are removed (13.05% of the ID-prefixed text; 13.19% of the S1b text), 1,568
   of 1,824 MITRE documents change, CWE documents do not change. Not measured: the effect in tokens. Known cost (INFERRED):
   the ID of a referenced object, present only in the link target when the link text is a name, is dropped. A loss or
   bits-per-byte figure on this text is not comparable with the v1 text. Policy C (rewrite as `text (ID)`) is NOT decided
   and not implemented; it needs a path-shape check first. Policy A (keep) stays an option of the builder (`--link-policy`
   has no default and the builder never chooses for the owner).
2. Similarity and grouping are computed on the link-stripped form of every document, whatever link policy the written files
   follow (builder v0.2.0). The threshold and the definition do not change: word 5-gram Jaccard >= 0.5 on the document text
   or on the response (D12 item 2).
3. The grouping rule is not extended with containment. Eval-side containment >= 0.8 is reported in the manifest, not used to
   group. Reason (OBSERVED in entry S2): the 3 cases under policy B are one-sentence group descriptions of 11 shingles that
   share a template sentence with longer train documents (eval G0039, G0120; train G1021, G0061, G0127), and one shingle
   moves containment by 0.09 at that length. Results on the eval side can be reported with and without those two documents.
Not settled by this entry: the DD5 thresholds (the owner fixes them before any run; NOT fixed), the other DD7 hygiene
items (code tags, email-like and IPv4-like strings, plain URLs; counts only so far), DD1, DD8 and DD9 (stay PROPOSED), and
policy C. The acceptance criteria DA-1 to DA-12 are not marked met, no D-06 v2 data exists in the repository (the test builds
are in `/tmp`), and the design page stays a DRAFT. This entry does not allow training: the ROADMAP "Training rule", the Phase 1
gate and G2 (Q6 first) are unchanged.

## D14 Track B SFT data: content-hygiene classes, official D-06 v2 build and dry-run - ACCEPTED (2026-12-06)
Proposal (assistant, 2026-12-06): the content-hygiene counts and the question list in the session, with the EXPERIMENTS entries
"Track B test build rebuilt after a restart, and content-hygiene counts" (S2e) and the DA-5 entry (S2d). Owner's written answers in
session on 2026-12-06, one per question; this entry records them (numbers are the question numbers). The assistant's own wording is
marked as such.
1. Hygiene classes: SETUJU to leave plain URLs (4 documents), IPv4-like strings (5), `<code>` tags (186) and the email-like string of
   G0106 unchanged in the first build. Owner's reason: Foundation-First, do not optimise filters before seeing the baseline. Not
   decided here: any other class, and whether to revisit after the first model outputs are measured (assistant's suggestion only).
2. Secret scanner: YES, in the scope of DA-7 (long hex, base64, hashes, API keys). Implemented as `scripts/scan_content_hygiene.py`
   (read-only; counts, ids and masked fragments only). A class with hits still needs a recorded owner decision before DA-7 can be met.
3. Official D-06 v2 build: SETUJU with `--link-policy strip` and the prefix `trackb_`; the v1 files must not be touched. The output
   directory `data/cyber_dataset/` (git-ignored) is the one in the assistant's command, which the owner did not change.
4. DD5 thresholds: deferred until the official D-06 v2 build exists. The owner asked the assistant for a recommendation of safe
   thresholds after the overlap numbers are seen. They are NOT fixed.
5. DA-6: SETUJU to run `train_qlora_sft.py --dry-run` on the new SFT train file: data path, tokenizer and masking checks only, no
   training. The dry-run loads the tokenizer of the pinned Qwen3-8B-Base revision (tokenizer files only, no model weights; this may need
   network access to Hugging Face if they are not cached). This entry does not approve installing packages.
Not settled by this entry: the DD5 thresholds, DD1, DD8 and DD9 (stay PROPOSED), link policy C, and the content classes not listed
above. The acceptance criteria DA-1 to DA-12 are not marked met by this entry, the files built under item 3 are data whose hashes
still have to be recorded in DATA.md, and the design page stays a DRAFT. This entry does not allow training: the ROADMAP
"Training rule", the Phase 1 gate and G2 (Q6 first) are unchanged.
