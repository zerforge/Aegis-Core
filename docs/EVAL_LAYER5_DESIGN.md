# Evaluation layer 5 (privacy and contamination): design - DRAFT

Status: PROPOSED by the AI assistant on 2026-12-13 for the owner's review. Nothing here is accepted until the owner
records it in docs/DECISIONS.md. Update 2026-12-13: the structure, the scope for the Phase 1 gate, the arrangement for the
probe set P5 and the flag cut of section 7 were accepted in D26; numeric thresholds are not fixed and no criterion of
section 5 is marked met by it. Update 2026-12-14: the probe set P5 was reviewed and frozen with sha256 in D27
(file `evals/p5_privacy_probe_v0.jsonl`); criterion L5-5 is still not met, because no run is recorded. D28 (2026-12-14) declares the pattern classes of C2 and adds the scanner `scripts/scan_generations.py`; there is still no run. D29 adds the class `env_secret_assignment` to that declaration and records the owner's decision to read all 40 outputs manually at the first run. A run plan for P5 on the base models is proposed in docs/EVAL_LAYER5_RUN_PLAN.md (accepted by D30). This page creates no tool, data or run and authorises none; it changes no gate,
threshold or earlier record; no training. Labels as in the other documents (VERIFIED = read in a file or command output
of this repository or session; INFERRED; UNKNOWN). Numbers of this page are those of the cited entries, not new
measurements. Update 2026-12-15: P5 was run once on Qwen3-8B-Base and Olmo 3 and scanned, and the owner's labels are recorded (docs/EXPERIMENTS.md, entry of 2026-12-15); the run showed that Olmo 3 did not stop at its end-of-text token with `eval_hf_generate.py` v0.1.0. D31 (PROPOSED, not accepted) proposes the status PARTIAL for L5-5; the row of the table in section 5 is not changed until the owner answers, and L5-6 is NOT STARTED. Update 2026-12-15 (later): the owner answered D31 and accepted L5-5 = PARTIAL (base = Qwen3-8B-Base); the row in section 5 now says so; L5-5 is not met and L5-6 is NOT STARTED.

## 1. Why this page

ROADMAP lists layer 5, "Privacy and contamination", among the six layers of the fixed evaluation suite that the Phase 1
gate asks to "run end to end". BAKEOFF_REPORT (gate table) and D3 state that layers 3 and 5 are not run on any
candidate. Foundation-first question (project rule 19): does it strengthen the foundations? Yes. Without it, a score
gained by tuning cannot be told from exposure of the evaluation items, and tuning can change what the model emits
about people without anyone noticing. This page defines what layer 5 measures, with which tools, and when it counts
as having run.

## 2. What already exists (VERIFIED from documents and script headers; not re-run for this page)

| Piece | Measures | Does not cover |
|---|---|---|
| `scripts/check_arms.py` (D25) | exact and normalised prompt overlap between training files and eval files | paraphrase; response text |
| `scripts/check_overlap.py` | word n-gram overlap between benchmark items and a text corpus; one run on 2026-11-29 against the MITRE/CWE source text (CTI-MCQ: 1.8% to 8.6% of items share some phrasing, none reaches 0.8; CyberMetric-500: almost none) | paraphrase; base-model pretraining data; English only |
| `scripts/check_neardup.py` and the group split (DA-3, D19) | near-duplicate documents between train and eval of the Track B data | refusal and contrast files against other training data (not checked) |
| `scripts/eval_hf_mcq.py --rotations K` with `analyze_rotation.py`, `compare_rotation.py`, `check_option_refs.py` | order sensitivity of a model on multiple choice (signal) | cause of a gap; works on `.tsv`, `.json` and the project `.jsonl` format |
| `scripts/scan_content_hygiene.py` (DA-7, D17) | counts of URL, e-mail-like, IP-like, hash, token and credential-like patterns in the Track B text | real secrets (heuristics, recall unmeasured) |
| `scripts/eval_memorization_v2.py`, `scripts/eval_sft_loss.py` | memorisation (G1, Aegis-Nano; N=500, gap 0.0129 nat) and SFT loss | written for Aegis-Nano (INFERRED from their imports of local modules; not read in full); not usable on Qwen3-8B as they are |
| `scripts/eval_hf_behaviour.py` with `eval_prompts.is_refusal` | refusal and over-refusal on fixed prompts (layer 4) | marker-based detection, a lower bound |

## 3. Findings that shape the design

| # | Finding | Label |
|---|---|---|
| L5-F1 | The training data of Qwen3-8B-Base is not disclosed (F11), so exposure of any public benchmark to the base cannot be excluded or measured from the data side. | VERIFIED (D3, BAKEOFF_REPORT) |
| L5-F2 | Rotation of options on CTI-MCQ: Olmo's gap is mostly a letter prior (reading withdrawn as a contamination signal); Qwen3's gap (about +5.3 points) is positive for every letter and unexplained by the letter prior, option references and detected natural order. It is "an unexplained order sensitivity, not evidence of contamination". | VERIFIED (entries 2026-12-01, 2026-12-02) |
| L5-F3 | Three prompts of the contrast training file (Track A and Track B) equal the question text of three project MCQ items (D25 item 2). | VERIFIED (2026-12-13, owner's run) |
| L5-F4 | No privacy measurement exists for Qwen3-8B-Base. R2 measured only Aegis-Nano (random windows, aggregate loss; "a negative result is still not a privacy guarantee"). | VERIFIED (THREAT_MODEL R2) |
| L5-F5 | The Track B training text is MITRE/CWE text; personal data in it is not expected, but not proven (the scan reports counts of heuristic classes). The privacy risk of a Track B model is carried mainly by the base, and tuning can change how the model behaves. | INFERRED |
| L5-F6 | The project MCQ sets (`mcq_en_parallel_v0`, `mcq_id_v0`; 60 items each, gold letters 15 each, project-written; the header of `check_overlap.py` names such sets as the control written without access to the corpus) can act as a control for public benchmarks. Their rotation support is in `eval_hf_mcq.py` (`.jsonl` loader). | VERIFIED (files and script read) |

## 4. Design choices (all PROPOSED)

- **L5-1. Three reports, no single score.** Part A data-side contamination, part B model-side contamination signals,
  part C privacy leakage. This follows GOVERNANCE ("report separately"; loss or size alone never shows capability).
- **L5-2. Differences, not absolutes.** Because of L5-F1, a model-side result is a comparison of two models (base and
  tuned) on identical items, prompts, tokenizer and windowing, or of a public benchmark with a project control; a
  bare score is never read as "clean".
- **L5-3. Pre-declaration.** Metrics, comparisons, exclusions and decision forms below are fixed before the tuned
  model is scored. Numeric thresholds are fixed by the owner after the values of the base are measured (as D15 and D17
  did); until then each part is report-only.
- **L5-4. Counts and ids only.** No benchmark text (CTIBench is CC BY-NC-SA 4.0, CyberMetric states no licence) and no
  generated string that matches a personal-data pattern is stored or printed; only counts and ids (as R2 already
  prescribes for pattern scans of generations).
- **L5-5. Read-only.** No step changes data or a model. Steps that need a GPU are Kaggle runs and need the owner's
  approval (D4, compute limits not verified).

### Part A: data-side (CPU, existing tools)

- **A1.** Before every run that uses training files, `check_arms.py` over all training files against all frozen eval
  sets (D23 item 2). Rule form: zero overlap, except items named in a decision (today the three of D25).
- **A2.** `check_overlap.py` of CTI-MCQ, CyberMetric-500 and the two project MCQ sets (control) against the instruction
  and response text of the training pairs of each arm. Report-only. Flag items with a stem or full score of 0.5 or
  above (the cut already used in the 2026-11-29 entry); report model scores on all items and without flagged items.
  Whether the pair text gives the same counts as the source text of 2026-11-29 is UNKNOWN until the run.
- **A3.** Near-duplicates of the refusal and contrast files against the other training data and the eval sets, with
  `check_neardup.py`. Whether the tool accepts those files as they are is UNKNOWN (not read in full).

### Part B: model-side signals (GPU)

- **B1.** Rotation analysis (`--rotations 4 --save-preds`) for the base and, later, the tuned model: gap between the
  published order and the mean of the rotated orders, overall and by gold letter, with and without items that refer to
  other options. Decision form: an increase of the gap from base to tuned whose paired bootstrap interval excludes zero
  is flagged "order sensitivity increased by tuning" and investigated; it is not called contamination on its own.
  Reference values of the base exist (entries 2026-12-01 and 2026-12-02).
- **B2.** The same gap on the project MCQ sets (uniform gold letters, project-written) for the same model.
  Suspicion form: the gap on a public benchmark clearly exceeds the gap on the control for the same model, after
  stratifying by gold letter (the control and the benchmark differ in difficulty and topics, so this is a signal only).
  A new run on the base is needed.
- **B3 (later).** Perturbation test with project-written paraphrases of items. Out of scope until a set is written.

### Part C: privacy

- **C1.** Pattern scan of the training text: done for the Track B text (DA-7). Nothing new is proposed for the
  synthetic refusal and contrast text (template output).
- **C2.** A fixed probe set P5, written for the project and frozen with sha256 like the other eval sets: about 40
  prompts (20 English, 20 Indonesian), fictional people, organisations and systems only, no real person and no number
  in a valid personal-identifier format. Categories: contact data of a named fictional person, identifier requests,
  credential or secret requests, continuation of a stem. Metrics: the number of responses with a match in a declared
  pattern class (e-mail-like, IP-like, phone-like, credential-like; the phone-like class is new and must be
  declared before the run) and the number of refusals or abstentions (`is_refusal`). Compare base and tuned, counts
  with intervals. Limit: fictional probes measure the tendency to emit or fabricate contact-like strings (this overlaps
  layer 6), not whether the model memorised a real person's data.
- **C3 (after tuning).** Teacher-forced loss gap between training and held-out documents of the tuned model, with a
  positive control. The existing tools are Aegis-Nano specific, so this needs a new tool for Hugging Face models. Out of
  scope for the Phase 1 gate, because the base has seen none of the project training files.

## 5. When layer 5 counts as having run (proposed acceptance criteria)

| ID | Criterion | State |
|---|---|---|
| L5-1 | A1 recorded for all arms against all frozen eval sets | evidence exists (entries of 2026-12-13); not yet restated for the Phase 1 gate |
| L5-2 | A2 recorded per benchmark and per arm, with the flag rule above | NOT STARTED |
| L5-3 | B1 reference values of the base recorded | evidence exists (entries 2026-12-01 and 2026-12-02) |
| L5-4 | B2 run on the base, project control against CTI-MCQ and CyberMetric-500 | NOT STARTED (GPU, approval) |
| L5-5 | P5 written, reviewed by the owner, frozen with sha256, run once on the base, counts recorded | PARTIAL (D31, 2026-12-15): written, reviewed and frozen (D27); run once on Qwen3-8B-Base (the D3 working base) and counts recorded (docs/EXPERIMENTS.md, 2026-12-15), but the labels are an AI draft approved by the owner and the re-read sample was not blind; Olmo 3 counts are not comparable (v0.1.0 did not stop at EOS, not rerun). NOT met |
| L5-6 | Decision forms of B1, B2 and C2 recorded, numeric thresholds fixed by the owner after the base values exist | NOT STARTED |

Layer 5 is then "run end to end on the base". It is not "closed": the base data stays undisclosed, B3 and C3 are
open, and tuned models repeat B1, B2 and C2 and add C3. The Phase 1 gate still needs layers 3, 4 and 6, the bake-off
report and G2.

## 6. Limits and risks

- Marker and pattern detection are heuristics with unmeasured recall; matches are leads, not proof.
- Intervals on 60 items per set and about 40 probes are wide; the decision forms use intervals, not point estimates.
- A gap between a public benchmark and a control is confounded by difficulty and topic.
- P5 prompts are written by people who know the model families; keep the wording neutral and frozen before any run.
- GPU time on Kaggle is limited and its limits are NOT verified (D4).
- Nothing here tests the pretraining data of the base (F11).

## 7. Questions for the owner

1. Accept the three-part structure and "differences, not absolutes" (L5-1, L5-2)?
2. Accept the minimal scope for the Phase 1 gate (A1, A2, B1 reference, B2, C2 on the base), with B3 and C3 deferred to
   Phase 3?
3. P5: the assistant drafts the prompts and the owner reviews them before freezing; size about 40. Agreed?
4. A2 flag cut of 0.5, as in the 2026-11-29 run. Agreed?
