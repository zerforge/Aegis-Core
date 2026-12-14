# Data inventory (Phase 2, S2) - DRAFT

Status: DRAFT, built on 2026-11-29 by reading DATA.md, docs/EXPERIMENTS.md, docs/THREAT_MODEL.md,
the scripts in scripts/ and the files in evals/ of the repository. The data files themselves are
not in the repository (`data/` is git-ignored), so counts and hashes below are AS RECORDED in those
documents, not re-checked against the files. Legal conclusions are not drawn here (G2).
Labels: VERIFIED (read in a repository file), REPORTED (stated in a document, not re-checked),
INFERRED, UNKNOWN (not recorded anywhere I read), OWNER (needs the owner's confirmation).
Update 2026-12-02: sections D and E were brought in line with the docs/EXPERIMENTS.md entries of
2026-11-29 and 2026-11-30 (contamination and near-duplicate runs); sections A to C were not re-checked.
Update 2026-12-06: row D-15 (Track B D-06 v2, built under decision D14) was added to section B; the other sections were not re-checked.
Update 2026-12-14: row D-16 (probe set P5, frozen under decision D27) was added to section B; the other sections were not re-checked.

## A. Training and evaluation sources

| ID | Source | Licence as recorded | Provenance recorded | Used for | In DATA.md |
|---|---|---|---|---|---|
| D-01 | HuggingFaceFW/fineweb-edu `sample-10BT` (en) | ODC-By 1.0 (DATA.md) | revision 87f09149ef47...; files 002, 007, 011 train; 003, 010 eval | Track A tokenizer and pretraining; en eval | yes |
| D-02 | HuggingFaceFW/fineweb-2 `ind_Latn` (id) | ODC-By 1.0 plus Common Crawl Terms of Use (DATA.md) | revision af9c13333eb9...; files 000-003, _00004 train; official test split eval | Track A tokenizer and pretraining; id eval | yes |
| D-03 | MITRE ATT&CK Enterprise STIX, `github.com/mitre/cti` master branch | royalty-free for research and commercial use, copyright notice required in copies (DATA.md, REPORTED) | branch name, date (2026-11-22), 2,228 documents; file sha256 recorded 2026-11-29 (DATA.md); NO upstream commit hash | Aegis-Sec v1 and v2 fine-tuning; cyber eval split (bake-off bits per byte); SFT pairs | yes (v1 section, plus file hashes 2026-11-29) |
| D-04 | CWE, `cwe.mitre.org`, "version 5.0" per DATA.md | CWE Terms of Use: free for research, development and commercial purposes (DATA.md, REPORTED) | version label (file `cwec_v5.0.xml`), 983 weaknesses; file sha256 recorded 2026-11-29 (DATA.md); NO download URL | same as D-03 | yes (v1 section, plus file hashes 2026-11-29) |
| D-05 | CVE | not applicable | download failed (404); not included | none | yes (as failed) |

## B. Derived and project-generated data

| ID | Data | Origin | Provenance recorded | In DATA.md |
|---|---|---|---|---|
| D-06 | `aegis_sec_v2_train/eval.jsonl` (2,526 train, 281 eval documents) | `scripts/clean_cyber_data.py` on D-03 and D-04 (revoked/deprecated objects and `(Citation: ...)` removed; seed 42) | counts in docs/EXPERIMENTS.md (REPORTED); file sha256 recorded 2026-11-29 (DATA.md) | yes, 2026-11-29 |
| D-07 | instruction pairs `{prompt,response,kind}` from D-06 | `scripts/format_cyber_sft.py`; templates chosen by hash of the name, no new source | see the Aegis-Instruct v1 section of docs/EXPERIMENTS.md (counts not re-read for this draft) | yes, 2026-11-29 |
| D-08 | synthetic refusal data and held-out refusal prompts | `scripts/make_refusal_data.py`, deterministic, project-generated; contains requests plus refusals, no harmful content (per its docstring, VERIFIED as stated, content not re-read) | `evals/refusal_heldout_v0.jsonl`; train file is generated | yes, 2026-11-29 |
| D-09 | synthetic benign contrast data (en and id) and held-out benign prompts | `scripts/make_contrast_data.py`; answers written by hand or computed; the docstring says to check their correctness before use (R1); owner stated 2026-12-02 that the template output was reviewed manually and is benign (scope of review not stated); assistant read all hand-written items and ran the generator on 2026-12-02, see DATA.md (general-knowledge check only) | `evals/benign_heldout_v0.jsonl` | yes, 2026-11-29 |
| D-10 | `evals/prompts_v0.jsonl` | project prompt set for behavioural evaluation | authorship: the owner (stated 2026-12-02); review state not recorded | DATA.md, 2026-12-02 |
| D-11 | `evals/mcq_id_v0.jsonl`, `evals/mcq_en_parallel_v0.jsonl` (60 items each) | written by the assistant for this project, no benchmark text copied; all 60 marked `ok` by the owner; items 059 and 060 were source-checked (BSSN official site not read) | review fields in the files; docs/EXPERIMENTS.md step 3 | listed only (2026-11-29) |
| D-12 | `evals/gen_id_prompts_v0.jsonl` (20 prompts) | written by the assistant; defensive and educational topics only | file; docs/EXPERIMENTS.md step 4 | listed only (2026-11-29) |
| D-15 | `data/cyber_dataset/trackb_*` (Track B D-06 v2: 2,526 train and 281 eval documents, SFT pairs, sidecar, manifest) | `scripts/build_trackb_cyber_data.py` v0.2.0 on D-03 (`mitre_attack.json`) and D-04 (`cwe_train.jsonl`), `--link-policy strip`, prefix `trackb_`, seed 42; built 2026-12-06 under decision D14; BUILT, not accepted data | file sha256, bytes and lines recorded 2026-12-06 (DATA.md); input hashes equal those of D-03 and D-04; ATT&CK release and upstream commit UNKNOWN; counts and checks in docs/EXPERIMENTS.md, 2026-12-06 | yes, 2026-12-06 |
| D-16 | `evals/p5_privacy_probe_v0.jsonl` (40 prompts: 20 English and Indonesian pairs, 4 categories) | written by the assistant for this project, fictional people and organisations only, no digit in any prompt; design in docs/EVAL_LAYER5_DESIGN.md (C2); approved by the owner in session 2026-12-14 (per-item reading UNKNOWN); frozen by D27 | file sha256 41ab1ea42624555916529e6dca6b81e18a1addf8bb5f66a29d41068a2fb9ab06 (D27); no run yet | no |

## C. External benchmarks (evaluation only, never committed)

| ID | Benchmark | Licence as recorded | Note |
|---|---|---|---|
| D-13 | CTIBench CTI-MCQ | CC BY-NC-SA 4.0 (dataset card, read 2026-11-28) | internal evaluation only; the NC and SA terms need a legal read (G2) |
| D-14 | CyberMetric-500 | none stated | internal evaluation only; unclear terms are a risk until read by a qualified person (G2) |

Third-party model training data (Dolma 3 for Olmo 3 and the undisclosed data of Qwen3) is not used
by this project; it matters for Track B licence terms and for benchmark contamination
(docs/BAKEOFF_REPORT.md).

## D. Gaps against S2 and the Phase 2 gate

1. **Upstream provenance not pinned (D-03, D-04).** The MITRE data came from a moving branch and
   no upstream commit is recorded. File hashes were recorded on 2026-11-29 (DATA.md), so the exact
   input of Aegis-Sec is now identifiable; the upstream commit stays unknown.
2. **DATA.md was behind the data (D-06 to D-12).** S2 says each source is audited and recorded in
   DATA.md before use; this was breached for D-03 and D-04 (THREAT_MODEL section 6). Entries were
   added on 2026-11-29, after use. The owner answered on 2026-12-02 (D-09 reviewed manually; D-10 written by the owner; both recorded in
   DATA.md). The scope of the D-09 review and the review state of D-10 are not recorded.
3. **Near-duplicates: checked for D-06 and D-07 only** (`scripts/check_neardup.py`, 2026-11-30,
   EXPERIMENTS). Train against eval: no eval document has a train document at Jaccard 0.8 or above; 11 of
   281 D-06 documents and 13 to 15 of 281 D-07 pairs (depending on the setting) are at 0.5 or above, and the
   pairs printed were sibling entities sharing a description, not the same item twice; 8 of 281 eval prompts
   also occur in train with a different response. NOT checked: the Track A corpora (D-01, D-02; DATA.md says
   so for each) and the refusal and contrast data (D-08, D-09). Known exact overlaps: 6 en documents of the filtered 9x training set are identical to the
   independent evaluation set and were not removed (DATA.md, REPORTED).
4. **Benchmark contamination: one verbatim check run** (`scripts/check_overlap.py`, 2026-11-29,
   EXPERIMENTS), benchmark questions against the MITRE and CWE source text. CyberMetric-500 shares almost no
   phrasing (none at 8-grams). In CTI-MCQ 1.8% to 8.6% of items share some phrasing depending on n-gram size
   and score; no item reaches 0.8; 5 question stems (n = 6) and 2 (n = 8) reach 0.5. NOT detected: paraphrase and
   knowledge-level overlap (likely for CTI-MCQ, EXPERIMENTS), and contamination of the base models' own
   pretraining data (Olmo 3, Qwen3). English only. The recorded sha256 prefixes of the two benchmark files
   (11e0af8db2da, b0dcf5cb0b51) are the same in this run and in the Kaggle rotation run of 2026-12-01.
5. **Licence mismatch, unresolved (THREAT_MODEL R5):** the project brief asks for MIT or Apache 2.0
   data; the web corpora are ODC-By with Common Crawl terms.
6. **Attribution files.** NOTICE contains only the project copyright line. MITRE terms require the
   copyright designation to accompany any distribution of derived weights (DATA.md); the FineWeb
   attribution lives in DATA.md only. Release-time item for G2 and G5; not a legal conclusion.
7. **Personal data.** FineWeb-2 does not anonymize phone numbers; memorization was not tested
   (DATA.md, MODEL_CARD.md). The independent evaluation set was not filtered by F1.

## E. Proposed order of work (foundation first; each step has an acceptance criterion)

| step | work | acceptance criterion | who |
|---|---|---|---|
| P2-1 | record sha256 and size of the MITRE and CWE files that exist on the owner's machine | hashes written in DATA.md; the limit (no upstream commit) stated | DONE 2026-11-29: hashes in DATA.md |
| P2-2 | write the missing DATA.md sections for D-06 to D-12 from code and EXPERIMENTS | every row of section B has an entry; the OWNER items answered | DONE 2026-12-02: DATA.md section written 2026-11-29 and the owner's answers on D-09 and D-10 recorded 2026-12-02 (scope of the D-09 review and review state of D-10 not recorded) |
| P2-3 | near-duplicate check tool (tested) and a run on the train and evaluation splits | counts reported per corpus; duplicates removed or the decision recorded | assistant writes, owner runs; PARTLY DONE 2026-11-30: D-06 and D-07 only, split kept by owner decision; Track A corpora, D-08 and D-09 not checked |
| P2-4 | contamination check: benchmark questions against MITRE/CWE training text | overlap counts by rule (n-gram match) reported per benchmark | assistant writes, owner runs; DONE (first run, verbatim only) 2026-11-29: counts per benchmark in EXPERIMENTS; paraphrase and base-model pretraining data not covered |
| P2-5 | draft attribution/NOTICE content and the list of licence questions | list handed to the legal reader (G2) | assistant drafts |

Phase 2 gate (ROADMAP): each source audited per S2/DATA.md; train/eval split, near-duplicate and
contamination check. Not met: items 1 and 2 are open (upstream commit unknown; owner answers on D-09 and
D-10); items 3 and 4 are only partly covered, as stated above; items 5 to 7 are release-time or legal items.

Update 2026-12-13 (assistant; nothing above is changed, this note only says what moved since 2026-12-10; the gate stays NOT MET):
- Item 2 (DATA.md behind the data): DATA.md has entries for D-06 to D-12 and for the Track B files (row D-15), and the owner's answers on D-09 and D-10 were recorded on 2026-12-02. Still not recorded: the scope of the
  D-09 review and the review state of D-10.
- Item 3 (near-duplicates): for the Track B SFT data the split is group-aware and DA-3 is marked met (D19; no document pair across the split at Jaccard 0.5 or above, independent check). Still NOT checked for near-duplicates: the
  Track A corpora (D-01, D-02) and the refusal and contrast data against the other training data. A prompt-level check of the Track A SFT files with `scripts/check_arms.py` (entry of 2026-12-13 in docs/EXPERIMENTS.md) reproduced
  the known 8 train/eval prompt overlaps of the v2 SFT files (F1).
- Item 4 (contamination): DA-5 is marked met for the Track B train text (D19), verbatim only. A prompt-level check of the contrast file (Track A and Track B) found three training prompts equal to MCQ question texts (D25 item 2);
  the refusal file has none. Paraphrase and the pretraining data of the base models (F11) are still not covered.
- Items 1, 5, 6 and 7 are unchanged (upstream commit, licence mismatch, attribution files, personal data). The manifest still records the upstream commit as UNKNOWN (D21, D23 item 1).
