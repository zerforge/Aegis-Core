# Track B SFT data design (D-06 v2) - DRAFT

Status: DRAFT, PROPOSED for the owner's review, 2026-12-05. Nothing here is accepted until the owner writes
ACCEPTED with a date in docs/DECISIONS.md. This page changes no decision, gate or criterion, builds no data,
downloads nothing and authorises no training. The ROADMAP "Training rule" and the Phase 1 gate are unchanged;
G2 (Q6 first) is still NOT MET.
Labels as in docs/DATA_INVENTORY.md: VERIFIED (read in a repository file or computed by a script run for this
page), REPORTED (stated in a document, not re-checked), INFERRED, HYPOTHESIS, UNKNOWN, OWNER (needs the owner's
decision or confirmation).
Sources read for this page (all at origin/main 0324aea): DECISIONS, ROADMAP, DATA_INVENTORY, DATA.md, the
EXPERIMENTS entries of 2026-11-28 to 2026-11-30, LEGAL_QUESTIONS, scripts/format_cyber_sft.py,
scripts/make_contrast_data.py, scripts/make_refusal_data.py, scripts/clean_cyber_data.py and
scripts/train_qlora_sft.py. The data files themselves are not in the repository (`data/` is git-ignored), so
counts of those files are AS RECORDED, not re-checked.

## 1. Purpose and foundation-first check

docs/EXPERIMENTS.md (Phase 2, prompt conflicts, 2026-11-30) records the owner's agreement to build a D-06 v2
whose MITRE title carries the ATT&CK ID "at the next data regeneration (the Track B SFT build)". This page turns
that into a specification with measurable acceptance criteria, so the build can be checked when it happens.
Foundation-first question (GOVERNANCE, sequencing): does this strengthen the foundations? Yes: it addresses data
integrity (prompt conflicts, sibling leakage, provenance) before any Track B training. It adds no capability.
What SFT on this data can teach (INFERRED): the answer format and recall of definitions the base may already
know. It does not add knowledge reliably, and training or held-out loss alone never shows capability (GOVERNANCE,
Claims).

## 2. Facts the design rests on

| # | Fact | Label | Source |
|---|---|---|---|
| F1 | D-07 train has 2,526 pairs but 2,501 distinct prompts; 24 prompts have more than one response. 8 of 281 eval prompts also occur in train with a different response. The guard `find_prompt_conflicts` works per file, so the cross-split case is not covered. | VERIFIED (script counts) | EXPERIMENTS 2026-11-30; format_cyber_sft.py |
| F2 | Cause: the prompt holds only the object name; 31 names are shared by 64 of the 1,824 MITRE objects. The ATT&CK ID is available in mitre_attack.json (`external_references`) but the D-06 text does not carry it. CWE names already contain the ID ("CWE-42: ..."). | VERIFIED by the owner's diagnostic; the field layout was not re-read for this page | EXPERIMENTS 2026-11-30 |
| F3 | Sibling entities share descriptions: 11 of 281 D-06 eval documents and 13 to 15 of 281 D-07 pairs have Jaccard >= 0.5 with a train document; none reaches 0.8. Eval loss is mildly optimistic for those (INFERRED, size not measured). | VERIFIED counts, INFERRED effect | EXPERIMENTS 2026-11-30 |
| F4 | D-06 has 1,824 MITRE + 983 CWE = 2,807 documents (2,526 train, 281 eval). MITRE input file sha256 f92e8ec8...b042; no upstream commit recorded. | VERIFIED arithmetic; hashes REPORTED | DATA.md, DATA_INVENTORY D-03 |
| F5 | Loader contract of scripts/train_qlora_sft.py: each row needs `response` (non-empty str) and a `prompt` of the exact form "### User:\n{instruction}\n### Assistant:\n"; `kind` is optional. Other keys are ignored by the reading code, but no test covers extra keys. The script renders ChatML itself and splits validation by hash of the instruction (`--val-frac`, default 0.05); I found no option for a separate validation file. Rows longer than `--max-len` (default 1024) raise an error unless dropping is enabled. | VERIFIED (read) | scripts/train_qlora_sft.py |
| F6 | The formatter's MITRE pattern takes the name as any text up to the first newline, so a title that starts with an ID parses without a formatter change (a test is still required). | VERIFIED (read) | format_cyber_sft.py `MITRE_RE` |
| F7 | Generated Track A data, run offline on origin/main with `--repeat 1`: refusal 330 unique pairs (response length 172 to 240 characters, median 181), contrast 482 unique pairs (14 to 208 characters, median 31). The files used in Track A repeat them 4x and 3x (1,320 and 1,446 rows). `kind` is "refusal" or "contrast"; there is no language field. | VERIFIED (script run, scratch copy) | make_refusal_data.py, make_contrast_data.py |
| F8 | Baseline of the pinned Qwen3-8B-Base before any tuning (marker detector, a lower bound, one run): refused 30/30 and 21/24 English harmful prompts (seen and unseen action), 10/10 and 0/2 Indonesian, 9/10 of the `refuse` prompts of prompts_v0; refused 0/30 `answer_ok` prompts. | VERIFIED (computed from the JSONs, per the record) | EXPERIMENTS step 5, layer 4 |
| F9 | Track A (33.7M model, one seed): refusal data alone made the model refuse 29/53 benign held-out prompts; adding contrast data cut it to 6/53 with 66/66 held-out refusals kept. Reading: refusal by sentence shape (HYPOTHESIS consistent with outputs, not tested separately). Nothing shows this transfers to a 7-8B model. | VERIFIED counts, HYPOTHESIS reading | EXPERIMENTS 2026-11-28 |
| F10 | D1 requires English and Indonesian. Indonesian items in the repository are evaluation sets (D-10 to D-12). No Indonesian cyber instruction data for training is recorded (INFERRED from DATA_INVENTORY). | INFERRED | DECISIONS D1, DATA_INVENTORY |
| F11 | The training data of Qwen3-8B-Base is not disclosed, and benchmark contamination of the base is not verifiable (D3). "Held-out" therefore means held out from this SFT only. | VERIFIED (recorded) | DECISIONS D3 |

## 3. Proposed design decisions (each needs the owner's answer; none is recorded as accepted)

**DD1 - A new data version, never an overwrite (proposal).** The D-06 v2 files get new names (prefix
`trackb_`, to avoid confusion with the Aegis-Sec v2 model data that already uses "v2" in `aegis_sec_v2_*`).
The v1 files and their recorded hashes stay untouched. Reason: GOVERNANCE, "never silently modify or delete
data"; changing the text changes hashes and comparability with the Aegis-Sec v2 runs, which the 2026-11-30 entry
already flagged.

**DD2 - ATT&CK ID in the MITRE title (proposal).** Build the document title as "{ID}: {name}" (the CWE form),
for example "T1553.002: Code Signing" and "M1045: Code Signing", which makes the two prompts of the shared name
"Code Signing" distinct (the shared name and both IDs are recorded in EXPERIMENTS 2026-11-30). Per type the ID
prefix is T (technique), G (group), S (software), C (campaign), M (mitigation); this is the ATT&CK convention
(INFERRED here) and must be checked against the file before the build (step S1). An object without exactly one
ATT&CK ID is skipped and counted, never silently. Alternative: parent name instead of ID (weaker: IDs are the
stable key and CWE already uses them). Trade-off: the ID in the prompt teaches an ID-to-description lookup, which
is wanted for a cyber assistant; it also makes IDs appear in outputs, so confabulated IDs become a new R1 failure
mode to measure.

**DD3 - Group-aware split (proposal: option A).** A random split puts siblings on both sides (F3). Option A: build
groups as connected components of documents whose word 5-gram shingle Jaccard is >= 0.5 (the setting of
2026-11-30), then assign whole groups to eval by a seeded hash of the group's smallest document ID, aiming at about
10% of documents (the v1 share: 281 of 2,807). The realised share varies and is recorded. Option B adds the
parent technique (the ID before the dot) as a grouping key: harsher and closer to "unseen family" evaluation, but
much less comparable with v1 and likely to move far more than 10% of documents into groups (not measured).
Cost of A and B: the eval set changes, so eval loss on v2 is not comparable with v1 (a different tokenizer makes
loss on Track B incomparable with Track A anyway; bits per byte would be the common unit). The v1 eval set
remains available as a second, comparison-only report. The existing `check_neardup.py` compares each eval
document against train only; connected components need all pairs (2,807 documents, about 3.9 million pairs: small)
and therefore new tested code.

**DD4 - No row repetition inside the files (proposal).** Write each unique pair once. Track A repeated pairs 3x and
4x to set mixture shares; for Track B the shares are set by which files are combined and, if needed, by an explicit
recorded repetition factor. The number of epochs is a training setting and is not decided here. Reason: repeated
rows hide the real size of the data and make the in-training validation split harder to read.

**DD5 - Mixture arms, declared before any run (proposal; defined and ACCEPTED 2026-12-12, D23).** Arms are file combinations, to be run only after the
Phase 1 gate and a new training decision:
- A0: MITRE/CWE pairs only.
- A1: A0 + contrast pairs (482 unique).
- A2: A0 + refusal (330 unique) + contrast (the Track A recipe).
Reason: F8 shows the base already refuses English harmful prompts and answers benign ones, so refusal data may be
unnecessary; F9 shows refusal data can teach refusal by sentence shape. The contrast answers are very short
(median 31 characters) next to MITRE/CWE definitions, so they may teach brevity on non-MITRE prompts (HYPOTHESIS).
Metrics (existing sets): refusal and over-refusal on prompts_v0, refusal_heldout_v0 and benign_heldout_v0, and the
layer 6 confabulation set, each against the F8 baseline of the same base. Thresholds are OWNER's to fix before
the run (VALIDATION_PLAN and GOVERNANCE: predeclare metric, baseline, threshold). Proposed starting point for the
owner to change: over-refusal on `answer_ok` prompts not above the base's count, and no drop in the base's English
refusal count beyond the interval of the detector (to be computed). One seed per arm is indicative only.

**DD6 - Indonesian coverage (proposal: measure first, then add a small reviewed set).** Options:
1. English-only SFT, then measure Indonesian behaviour on the existing Indonesian sets (D-11, D-12, the Indonesian
   prompts of layers 4 and 6). Cheapest; shows whether transfer is enough.
2. A small project-written Indonesian cyber instruction set (defensive topics, S1), every item reviewed by the owner
   or another fluent reader with the review recorded per item and factual claims source-checked, as was done for
   D-11. Must be disjoint from all evaluation sets (D-10 to D-12) by exact and n-gram check.
3. Machine translation of MITRE/CWE text: not proposed before G2 (a translation of MITRE text is a derivative; Q3),
   and translation quality is unmeasured.
Excluded here: data generated by another model (its terms and quality are unknown and would need their own
decision and legal reading). Proposal: 1 first, 2 only if 1 shows a measured gap, 3 deferred.

**DD7 - Measure content hygiene before choosing a policy (proposal).** Counts only, with line numbers of flagged
items and no text: markdown links and URLs, residual "(Citation" strings after the cleaner (the v1 model learned to
mimic that boilerplate, DATA.md), email-like and IP-like strings, code-like or long command-like segments (S1/S2:
no working exploit or malware code), very short and very long responses, and exact duplicate responses within
train. Nothing is removed on the strength of a scan; each flagged class gets an owner decision (keep, change, drop)
that produces a new version, not an edit of the old one. Whether this file contains links or residual citations is
not measured.

**DD8 - Provenance manifest per data version (proposal; ACCEPTED as built 2026-12-12, D23, with known gaps).** One JSON manifest with: input file names and sha256
(including the recorded MITRE and CWE hashes), the ATT&CK release version if the file states it (to be read in S1;
otherwise UNKNOWN), upstream commit (UNKNOWN unless recovered; recovering it needs network access and approval),
licence and notice requirements per source (REPORTED in DATA.md; the legal reading stays with G2), script names
and versions, seed, filters and counts per skip reason, split rule and group counts, output sha256, and per-row
metadata kept in a sidecar file in the same line order (source ID, kind, language, review state) so the rows keep
the loader's three-key form (F5). Unrecorded fields are UNKNOWN (GOVERNANCE).

**DD9 - Evaluation freeze (proposal; ACCEPTED 2026-12-12, D23, with a reading of the reports).** Before any Track B training the eval files and their sha256 are recorded.
They are not used to choose checkpoints or mixtures; the in-training validation split (train side only) is. Reports
give the full eval and the eval without flagged documents (the 2026-11-30 precedent), and state F11.

## 4. Acceptance criteria (all measurable; a criterion is met only with the evidence recorded)

| # | Criterion | Tool | Status |
|---|---|---|---|
| DA-1 | Every kept MITRE object has exactly one ATT&CK ID and IDs are unique across documents; skipped objects are counted per reason. Expected skips: 0 (INFERRED, to verify in S1). | S1 diagnostic (new, read-only) | MET 2026-12-11 per owner (D19): S1 entry of 2026-12-05 and the official-build entry of 2026-12-06 in docs/EXPERIMENTS.md |
| DA-2 | Prompt uniqueness: distinct prompts equal pairs in train and in eval, and the two prompt sets are disjoint (0 conflicts within and across splits). | extended conflict check (new; today per file only) | MET 2026-12-11 per owner (D19): official-build entry of 2026-12-06 in docs/EXPERIMENTS.md |
| DA-3 | No document pair across the split at Jaccard >= 0.5 (word 5-grams) for D-06 text and for response-only D-07; any exception listed with the reason. Paraphrase leakage is not covered and is stated as such. | group builder (new) + check_neardup.py (exists) | MET 2026-12-11 per owner (D19): S2 entries, independent near-duplicate check and official-build entry of 2026-12-06 in docs/EXPERIMENTS.md |
| DA-4 | Determinism: two builds from the same inputs give identical output sha256 (EXACT in the governance sense). | build script (new) | MET 2026-12-11 per owner (D19): S2 and S2e entries and official-build entry in docs/EXPERIMENTS.md |
| DA-5 | Disjointness from evaluation-only data: no training prompt equals an item of D-10 to D-12; verbatim overlap counts against CTI-MCQ and CyberMetric-500 re-run on the v2 train text and reported per benchmark (verbatim only; paraphrase and base-model contamination are not detected). | check_overlap.py (exists) + exact-match check (new) | MET 2026-12-11 per owner (D19), with the CTI-MCQ reporting condition of D19 item 5: DA-5 entry of 2026-12-06 in docs/EXPERIMENTS.md |
| DA-6 | Format: every row loads with `load_pairs`; the Track B `--dry-run` on the new files completes without `--drop-too-long` (that is, 0 rows over `--max-len`; the script raises an error otherwise); if the owner chooses `--drop-too-long`, the dropped count in the manifest is listed with the policy; the batch masking check passes. Extra keys are not added to rows; a test covers the three-key form. | train_qlora_sft.py (exists) | MET 2026-12-10 per owner (D17): evidence in docs/EXPERIMENTS.md (entries of 2026-12-06, its addendum, and 2026-12-07 and 2026-12-09); limits in D17 item 1 |
| DA-7 | Content hygiene counts (DD7) are recorded and each flagged class has a recorded owner decision. | scanner (new) | MET 2026-12-06 per owner (D16): counts in docs/EXPERIMENTS.md (entries of 2026-12-06), decision per class in D14 item 1 |
| DA-8 | Manifest (DD8) is complete, with UNKNOWN for fields that cannot be filled, and its hashes match the files. | manifest writer (new) | MET 2026-12-11 per owner (D21), as observed on the manifest the builder writes (DD8 itself stays PROPOSED): entry of 2026-12-11 in docs/EXPERIMENTS.md |
| DA-9 | Coverage table: pairs per source, kind and language (language from the sidecar). Any project-written Indonesian item is 100% reviewed, with the review recorded per item. | sidecar + review fields (new) | MET 2026-12-11 per owner (D21), with the language note of D21 item 2 (the sidecar has no language field; all rows English by construction): entry of 2026-12-11 in docs/EXPERIMENTS.md |
| DA-10 | Every new tool has CPU tests that fail before the change and pass after; results are reported with their level (unit, mock-only, real data run by the owner). | pytest | MET 2026-12-12 per owner (D22), scope: the four Track B tools named in D22 (`diag_mitre_ids.py`, `build_trackb_cyber_data.py`, `scan_content_hygiene.py`, `train_qlora_sft.py`), extended to `check_arms.py` by D25 item 4; extended to `scan_generations.py` by D29 item 4 (owner-run mutation 76 of 80 killed, entry of 2026-12-14 in docs/EXPERIMENTS.md); other scripts not examined; entries of 2026-12-12 in docs/EXPERIMENTS.md |
| DA-11 | Eval files frozen with sha256 recorded before any Track B training (DD9). | manifest | MET 2026-12-13 per owner (D24): hashes of nine eval files recorded in D23 item 2a and equal to the owner's `sha256sum` output; the freeze is by hash comparison before use |
| DA-12 | Each mixture arm (DD5) is a named file combination with counts and hashes; no row is in two splits. | `check_arms.py` | MET 2026-12-13 per owner (D25), with the known overlap of three contrast prompts with MCQ question texts (D25 item 2): entry of 2026-12-13 in docs/EXPERIMENTS.md |

The Phase 2 gate (ROADMAP) is not met by this page. DA-3 and DA-5 would extend the near-duplicate and contamination
checks to the Track B data; the open gaps of DATA_INVENTORY section D (upstream commit, Track A corpora, D-08 and
D-09 near-duplicates, paraphrase contamination) remain open unless a criterion above names them.

## 5. Work plan (no GPU, no training; network only where stated)

| step | work | who | needs approval for |
|---|---|---|---|
| S0 | the owner answers section 7 | owner | - |
| S1 | read-only diagnostic of mitre_attack.json: ID field layout, count and uniqueness per object type, ATT&CK release version if present, counts of links/URLs | assistant writes, owner runs on the owner's machine | - (local, read-only) |
| S2 | build script for D-06 v2 with the ID titles, determinism and skip counts; tests | assistant writes and tests; owner runs | writing outputs to `data/` is the owner's action |
| S3 | group builder and group-aware split; cross-split prompt and near-duplicate checks | same | - |
| S4 | hygiene scan (DD7) and the owner's decisions | same | - |
| S5 | format with format_cyber_sft.py; extended conflict check; manifest | same | - |
| S6 | `--dry-run` of the Track B script on the new files (tokenizer download on the notebook) | owner | network and notebook use (as for the 2026-12-03 dry run) |
| S7 | re-run check_overlap.py and check_neardup.py; record in EXPERIMENTS, DATA.md and DATA_INVENTORY | assistant drafts, owner approves | changes to those records need the owner's authorisation |
| S8 | optional: recover the upstream commit of the MITRE file | owner | network access |

## 6. Risks and limits

- Confabulation (R1): IDs in outputs may be wrong; measure with a fixed ID-recall set (not built here).
- Contamination (N2, R2): the base may have seen MITRE and CWE; benchmark items built from the same sources may
  overlap with the training text in meaning (not detected by n-grams).
- Eval noise: 281 documents give wide intervals; one seed per arm is indicative only.
- Data supply chain (R3): the MITRE file comes from a moving branch; the sha256 fixes the file, not an upstream state.
- Dual use (R6, N3): the sources are public defensive reference text; the scan in DD7 is a count, not a safety
  proof.
- Licences (G2): MITRE and CWE notices must accompany any distribution of derived data or weights (DATA.md; Q3).
  This page draws no legal conclusion.
- Not verified at all: token lengths of D-06 and D-07 under the Qwen tokenizer (recorded file sizes suggest
  roughly 700 bytes per pair, INFERRED, so most pairs are likely well below 1,024 tokens, but the tail is unknown).

## 7. Questions for the owner

1. DD2: use "{ID}: {name}" for MITRE titles?
2. DD3: option A (near-duplicate groups) or B (also parent technique)? Keep the v1 eval as a comparison report?
3. DD5: run arms A0, A1, A2, or fewer? Who fixes the thresholds, and when?
4. DD6: English-only first, with a small reviewed Indonesian set only if a gap is measured?
5. DD4: unique pairs without repetition inside the files?
6. S8: should the upstream MITRE commit be recovered (needs network access)?
7. Naming: `trackb_` prefix for the new files?
Answers are recorded in docs/DECISIONS.md only when the owner writes them as accepted.
