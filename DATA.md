# Data Sources and Licenses

Status (2026-11-03): the full sample (see "Full sample") and an independent
evaluation set (see "Independent evaluation") have been downloaded and used for
tokenizer and model training and for evaluation. Both were downloaded and used
before this file was updated, which contradicts the earlier rule that this file
is updated first. The small trial run (2026-10-25, see "Trial run") only tested
the sampling script and is not used for training or evaluation.

## Source datasets

| Source | Language | License | Config |
|---|---|---|---|
| HuggingFaceFW/fineweb-edu | English | ODC-By 1.0 | sample-10BT |
| HuggingFaceFW/fineweb-2 | Indonesian | ODC-By 1.0, subject to Common Crawl Terms of Use | ind_Latn |

Only a small slice of each source is used (streamed, not fully downloaded).
Revisions are pinned in the next section.

## Pinned revisions

Checked on 2026-10-25 through the Hugging Face API (metadata only, no data downloaded).

| Dataset | Config / path | Revision (commit) | Last modified (UTC) | License tag |
|---|---|---|---|---|
| HuggingFaceFW/fineweb-edu | sample-10BT | 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 | 2025-07-11 | odc-by |
| HuggingFaceFW/fineweb-2 | ind_Latn | af9c13333eb981300149d5ca60a8e9d659b276b9 | 2025-10-27 | odc-by |

The dataset cards list FineWeb-Edu v1.4.0 (2025-07-11) and FineWeb-2 v2.1.1
(2025-10-27) as their latest changelog entries. These dates match the
last-modified dates above. Loading code must pass these commit hashes as the
`revision` argument so every contributor gets identical data.

Server-side file sizes (metadata, not downloaded): `sample/10BT` has 14 files
(about 28.5 GB); `data/ind_Latn/train` has 32 files (about 152.2 GB).

## Rules

- Raw data is NOT stored in this repository. The `data/` folder is git-ignored.
- Attribution to the sources above is required by ODC-By and is kept in this file.
- Evaluation documents are kept separate from tokenizer and model training data.
- The FineWeb-2 `test` split is reserved for evaluation only. It is never used
  to train the tokenizer or any model. The dataset card says most languages
  include a small test split that should not be trained on. Its presence for
  `ind_Latn` was verified on 2026-10-25 (metadata only): `data/ind_Latn/test`
  has 1 file of 58,341,633 bytes. It was not read or downloaded.
- FineWeb-Edu has only a `train` split on its card. English evaluation
  documents are held out from `sample-10BT` by a deterministic rule on the
  document `id` (see "Holdout rule") and excluded from training.
- Deduplication: exact duplicate texts are removed inside the sample (see
  "Sampling method"). Results for the full sample will be documented here.

## Sampling method

The sample is built by `scripts/sample_corpus.py` (version 0.1.4 as of 2026-11-14;
the trial run used 0.1.1). It plans first and downloads only when run with `--run`.

- Plan mode reads only parquet footers (metadata) and prints the worst-case
  traffic. No document text is read.
- With `--run`, only the `text` and `id` column chunks of the selected row
  groups are downloaded, using HTTP Range requests on the pinned revisions.
- Traffic caps per language: 150 MB for the trial profile and 400 MB for the
  full profile. The effective budget is 90% of the cap. The script never raises
  a cap by itself and stops if the plan does not fit. Its byte counter counts
  requested response bytes only; it is an estimate, not a measure of network
  traffic.
- Targets: trial = about 100 training documents per language; full = 100 MB of
  training text per language (Indonesian:English 50:50).
- Exact duplicate texts are removed within the sample (64-bit BLAKE2b digest of
  the text). Near-duplicates are not removed.
- Output goes to `data/`, which is git-ignored. `MANIFEST.json` records the
  script version and SHA-256, the pinned revisions, the files and row groups
  used, statistics, and checksums. It contains no document text and no
  document ids.

## Holdout rule

About 1% of the sampled documents (both languages) are set aside for evaluation.
A document is an evaluation document when

    int.from_bytes(sha256(utf8(id)).digest()[:8], "big") % 100 == 0

The decision depends only on the document `id`. Evaluation documents are written
to separate `*_eval.jsonl` files, are not counted toward the training target,
and are never used to train the tokenizer or any model. The official FineWeb-2
`test` split is a separate, additional evaluation source and is not read by
`sample_corpus.py`. It is read by `scripts/sample_eval.py` (see "Independent
evaluation").

## Trial run (2026-10-25)

A trial run of version 0.1.1 tested the script on the real sources. It
downloaded one row group per language (100 training documents each; 0 English
and 2 Indonesian evaluation documents) with about 20 MB of counted traffic
(about 21 MB measured on the network interface). The trial data was downloaded
before this section was written. It is for testing only: the cheapest row
groups were chosen, so it is not representative, and it is not used for
training or evaluation.

## Full sample (2026-10-30)

Built by `scripts/sample_corpus.py` v0.1.3 with `--profile full` on the pinned
revisions. Numbers below are read from `data/sample/MANIFEST.json`.

| Language | Source files used | Train docs | Train bytes | Holdout docs | Holdout bytes |
|---|---|---|---|---|---|
| en | 3 of 14 (`002`, `007`, `011`) | 20,633 | 100,001,478 | 201 | 1,069,075 |
| id | 4 of 32 (`000`-`003`, `_00004`) | 26,623 | 100,002,975 | 284 | 1,013,808 |

No exact duplicates were found inside the sample. Near-duplicates were not
checked. The holdout documents come from the same source files as the training
documents, so that separation is at document level only. The traffic cap was
400 MB per language (effective 360 MB); counted requests were about 70 MB (en)
and 93 MB (id).

## Full sample 2x (2026-11-11)

Built by `scripts/sample_corpus.py` v0.1.4 with `--profile full2x` on the same
pinned revisions and the same source files as the full sample (en `002`, `007`,
`011`; id `000`-`003`, `_00004`), with more row groups. Output is
`data/sample_2x/` (not tracked by git; see `MANIFEST.json` there).

Training documents byte-identical to an independent-eval document were removed
with `scripts/dedup_against_eval.py` (exact text match only): 1 en document, 0 id
documents. The result is `data/sample_2x_dd/`, which was tokenized with the same
tokenizer (sha256 `a31e3dcf2c889f7b44ced454e560676767fcba0e871fc9bb9c4c3cb017cf4153`)
into `data/tokens_2x`.

| Language | Train docs | Train bytes | Train tokens | Holdout docs | Holdout tokens |
|---|---|---|---|---|---|
| en | 42,094 | 203,905,805 | 49,464,996 | 392 | 448,522 |
| id | 53,894 | 204,777,386 | 43,859,999 | 561 | 450,286 |

Near-duplicates were not checked. As before, holdout documents come from the same
source files as the training documents. This corpus has not been filtered for
spam or advertising. A keyword count (not verified by reading documents) found
that about 9% of its id documents (4,754 of 53,894) contain online-gambling terms
(slot, judi, togel, gacor, maxwin) at a density above 0.5%, and about 27% trip a
broader commercial-keyword rule. The broader rule also matches ordinary words
(harga, situs, daftar), so it is not an estimate of spam.

## Full sample 9x (2026-11-16)

Built by `scripts/sample_corpus.py` with `--profile full9x` on the same pinned
revisions and the same source files as the full sample (en `002`, `007`, `011`;
id `000`-`003`, `_00004`), with more row groups. The manifest
(`data/sample_9x/MANIFEST.json`, created 2026-11-16T16:41:33Z, not tracked by git)
records the script sha256
`3ce9292e64c090aa7b8dad669522d2b5be0fcd0b63f2c674b8f09b5873ecf1aa` and the
version label 0.1.4; the label was not bumped when the `full9x` profile was added.
The traffic cap was 900 MB per language (effective 810 MB); counted requests were
about 558 MB (en) and 408 MB (id).

| Language | Train docs | Train text bytes | Holdout docs | Duplicates skipped by the sampler |
|---|---|---|---|---|
| en | 188,393 | 900,001,317 | 1,796 | 149 |
| id | 242,586 | 900,004,805 | 2,382 | 0 |

Raw output hashes (sha256): `en_train.jsonl` `8e10d492d37e2ca62de9c50c260f18672cb55888501277057049d708f92301d0`,
`id_train.jsonl` `4cd74052a5ad3609c0f124217c751f25ae9219cf5c31f5053d8012ccf53c4ee3`.

### Filter F1 (training split only)

`scripts/clean_f1.py` (sha256 starts with `8a9b502237eb`) writes
`data/sample_9x_clean/`. A document is dropped if it has fewer than 50 words or
contains any of the terms slot, judi, togel, gacor, maxwin, "situs slot" or
"bandar togel" (case-insensitive, whole words). One matching word is enough; there
is no density threshold. Bad JSON lines would be skipped without being counted,
but the counts below add up to the input counts, so none were skipped.

| Language | Dropped: short only | Dropped: core term | Total dropped | Kept |
|---|---|---|---|---|
| en | 57 | 406 | 463 (0.25%) | 187,930 |
| id | 72 | 27,898 | 27,970 (11.5%) | 214,616 |

The word "slot" can be legitimate in English (for example "time slot"); how many of
the 406 en documents are not gambling was not checked. Hashes of the kept files:
`en_train.jsonl` `e7c50107322a6fbec1e8f6e0176ea7082a8e2fbaa9734d90172bfb9b6c0a4f8a`,
`id_train.jsonl` `98b73d353974f9ecb657f334163fa55312b2a90e773196454ef669d2d2cde829`.
The holdout and the independent evaluation set were not filtered
(`sample_9x_clean` holds only train files).

### Tokens

Tokenized with the same tokenizer (sha256
`a31e3dcf2c889f7b44ced454e560676767fcba0e871fc9bb9c4c3cb017cf4153`) into
`data/tokens_9x_clean`: en 221,440,917 tokens, id 167,001,503 tokens, total
388,442,420; no document was skipped. `meta_train.json` sha256:
`2f84aca435dfc7a12ffb90c4ca903a8558e2d2cc2d135415e7b96b74035aa5ee`.

### Separation from the independent evaluation set

- Source files: no overlap. The independent evaluation set uses en `003` and `010`
  and the official id test split.
- Exact text (sha256 of the text), filtered train against the independent
  evaluation set: 6 en documents and 0 id documents are identical. These 6 were
  not removed, and the model trained on them. Their effect on the loss is expected
  to be small but was not measured.
- Exact text, filtered train against this corpus's own holdout: 0.
- The earlier full sample (30 Oct, `data/sample`) has 0 exact-text matches with the
  independent evaluation set in both languages.
- Near-duplicates were not checked.
- The independent evaluation set was not filtered: 455 of its 3,821 id documents
  and 9 of its 3,999 en documents contain one of the core terms. A model trained
  on filtered data is therefore evaluated on some documents of a kind it never
  saw.

## Independent evaluation

Built by `scripts/sample_eval.py` v0.1.0 to avoid sharing source files with
training. Numbers are read from `data/eval_indep/MANIFEST.json`.

| Language | Source | Docs | Bytes |
|---|---|---|---|
| en | FineWeb-Edu files `003`, `010` (not used for training) | 3,999 | 17,893,135 |
| id | FineWeb-2 official `ind_Latn` test split (`000_00000.parquet`) | 3,821 | 14,343,144 |

One English document was dropped as an exact duplicate of a training document.
English independence holds at file level only: near-duplicates and shared
upstream pages were not checked. The Indonesian test split is the official
separate split.

## Provenance (from the dataset cards)

- Both datasets come from Common Crawl web pages. Use is also subject to
  Common Crawl's Terms of Use.
- FineWeb-Edu keeps pages from FineWeb that scored 3 or higher (scale 0 to 5)
  with an educational-quality classifier. The classifier was trained on
  annotations produced by Llama-3-70B-Instruct. `sample-10BT` is a random
  sample of about 10B GPT-2 tokens.
- FineWeb-2 identifies languages with GlotLID, deduplicates per language
  across all snapshots, and applies per-language filters.

## Privacy

- FineWeb-2 anonymizes email addresses and public IP addresses. Phone numbers
  are not anonymized. The card states that other personal information is very
  likely still present.
- Both cards refer to a removal / opt-out process for personal data and for
  webmasters. Common Crawl respects robots.txt at crawl time.

## Bias and known limitations

- Adult and toxic content was filtered only at URL level. A significant number
  of documents that could be considered toxic or harmful remain, and web biases
  may be reproduced.
- FineWeb-Edu: code content is likely not prevalent, and processing was not
  tailored to individual websites.
- FineWeb-2: the language classifier can confuse closely related languages, and
  some filters may remove certain content disproportionately (the card gives
  poetry as an example).
- These are web-crawled datasets. They may contain copyrighted text, personal
  information, and social biases. The dataset license does not clear the rights
  of every underlying page.
- This is not legal advice.

## Attribution

This project uses data from HuggingFaceFW/fineweb-edu and
HuggingFaceFW/fineweb-2, released under ODC-By 1.0 and derived from Common
Crawl. Use is also subject to Common Crawl's Terms of Use. This is not legal
advice.

## Citations

- Lozhkov, Ben Allal, von Werra, Wolf. FineWeb-Edu: the Finest Collection of
  Educational Content. 2024. doi:10.57967/hf/2497
- Penedo et al. FineWeb2: One Pipeline to Scale Them All. 2025. arXiv:2506.20920

## Cyber Security Data (Aegis-Sec v1)

Data sourced on 2026-11-22 for the initial Aegis-Sec fine-tuning run.

- **MITRE ATT&CK:** Enterprise STIX data (`enterprise-attack.json`) downloaded from `github.com/mitre/cti` (master branch). 2,228 documents processed (includes some revoked and deprecated objects). Warning: 92.8% of this dataset contains `(Citation: ...)` markers, which the model learned to mimic. Not filtered. License: MITRE grants a royalty-free license for research and commercial use, but requires copyright designation in copies.
- **CWE (Common Weakness Enumeration):** Version 5.0 downloaded from `cwe.mitre.org`. 983 weaknesses processed. License: Free for research, development, and commercial purposes under CWE Terms of Use.
- **CVE:** Download failed (404 Not Found). Not included in v1.

**Note on Licence Compliance:** As of this commit, the weights for Aegis-Sec are strictly experimental and not published. If shared, the MITRE ATT&CK copyright and license terms must accompany the distribution.

## Cyber and SFT data files (recorded 2026-11-29)

Recorded from the `ls -l` and `sha256sum` output the owner printed for `data/cyber_dataset/`
on 2026-11-29 (VERIFIED: command output pasted into the session). The hashes identify the files on
the owner's machine; they do NOT identify an upstream release. The time is the file system's
modification time, not provenance. This section was written after the files were created and used
(the rule in "Rules" above is again not met in order).

| File | Bytes | Lines | Modified | sha256 | What |
|---|---|---|---|---|---|
| `cwe_data.xml.zip` | 2,119,263 | - | 2026-11-22 00:17 | `bcda44c9abf61ff977f50c3c6649eea5a97a7b0626b0396c2c3ec4bfb973a3dc` | CWE download archive |
| `cwec_v5.0.xml` | 19,105,731 | - | 2026-11-22 00:17 | `47165a9593def89c69b9ef50c34d99ac68db55df8373613e85e9cc9ceecefb1d` | CWE XML (version 5.0 per file name) |
| `mitre_attack.json` | 49,257,997 | - | 2026-11-22 00:13 | `f92e8ec8b0e6f56fa310063332ba8f7524330ef51286c1b7e5315f4d2ee0b042` | ATT&CK Enterprise STIX |
| `mitre_attack_train.jsonl` | 2,019,254 | 2,228 | 2026-11-22 00:14 | `ab09c6d95158893bbbc76cd6fa81f94c5b8fd7e4d238c0184e231f603fa0761f` | processed ATT&CK documents |
| `cwe_train.jsonl` | 388,414 | 983 | 2026-11-22 00:19 | `cf8208929d12ae24dbd108184d32548cb52b9ffcf64758a7f69734f2e2b8464a` | processed CWE documents |
| `aegis_sec_train.jsonl` | 2,407,668 | 3,211 | 2026-11-22 00:19 | `0ecbdb5d7904a2593ad8a7cb439aaf9812fe4a6b397dedb8435f330a44f0d3f9` | Aegis-Sec v1 training file (no holdout) |
| `aegis_sec_v2_train.jsonl` | 1,674,930 | 2,526 | 2026-11-23 21:30 | `43fe02513bb4cc62868685dbf213fde824b6cb76e48ecb50516eb4a25c10c5e0` | Aegis-Sec v2 train |
| `aegis_sec_v2_eval.jsonl` | 170,382 | 281 | 2026-11-23 21:30 | `23543ca08cd06078617ada4c3e769958ba6fca3acbbd1692242395825d2db8f0` | Aegis-Sec v2 eval (holdout) |
| `aegis_sec_v2_sft_train.jsonl` | 1,806,347 | 2,526 | 2026-11-25 21:37 | `c4a05701613495620e0de80d699d53148fd81cafd21622e6cc855be88ad47fec` | instruction pairs from v2 train |
| `aegis_sec_v2_sft_eval.jsonl` | 184,888 | 281 | 2026-11-25 21:37 | `0aea88de480ca63ee30271312d9d62b35a50eea5ff6e63aa3ce62950a1df075e` | instruction pairs from v2 eval |
| `aegis_refusal_sft_train.jsonl` | 460,436 | 1,320 | 2026-11-27 14:15 | `c540bf91f7cc39a17693408b29aea8a4addda8f1ffdb02eb7d077853ef96d3d7` | synthetic refusal pairs |
| `aegis_contrast_sft_train.jsonl` | 260,634 | 1,446 | 2026-11-27 18:36 | `6f7b3d5c1290d411fd6cd0e82a0e3c7467f934eeffeafcc1acbdbd386cbb9211` | synthetic benign contrast pairs |

Checks on the listing (VERIFIED arithmetic): 2,228 + 983 = 3,211 = lines of `aegis_sec_train.jsonl`;
v2 has 2,526 + 281 = 2,807 documents, 404 fewer than v1 (the removed objects are described as
revoked or deprecated MITRE objects in docs/EXPERIMENTS.md; the number removed per category was not
checked). The SFT files have the same line counts as the v2 files they come from, so no document
was skipped (INFERRED from equal counts). The refusal file is 330 unique pairs repeated 4 times
(1,320) and the contrast file 482 unique pairs repeated 3 times (1,446), as recorded in
docs/EXPERIMENTS.md.

Upstream provenance (limit): the MITRE ATT&CK data came from the `master` branch of
`github.com/mitre/cti` on 2026-11-22 (see "Cyber Security Data (Aegis-Sec v1)"). No upstream commit
hash was recorded then and none can be recovered from the file; the sha256 above fixes which file
was used. The CWE file name says version 5.0; the download URL was not recorded.

Generated data. Refusal pairs: `scripts/make_refusal_data.py` v0.1.0 with `--repeat 4`; contrast
pairs: `scripts/make_contrast_data.py` v0.1.0 with `--repeat 3` (commands in docs/EXPERIMENTS.md,
Aegis-Instruct v1 refusal section). Both are deterministic according to their docstrings. The
refusal file holds requests and refusal text with a redirect to defensive topics, not harmful
content (per the script docstring and docs/EXPERIMENTS.md; the file content was not re-read here).
The contrast answers are hand-written or computed; the script says to check their correctness
before use. The owner stated on 2026-12-02 that the template output was reviewed manually and is benign; the
scope of that review (all items or the templates) was not stated. On 2026-12-02 the assistant read every
hand-written item in `make_contrast_data.py` (23 capitals including held-out, 14 concept pairs, 8
general-knowledge pairs) and found them correct against general knowledge only, with no external source
consulted; one wording nuance: the zero-day answer says "unknown to the vendor or not yet patched", which is
broader than the common definition. The assistant also ran the generator on `main` (VERIFIED, counts and checks
by script): 482 training pairs and 53 held-out prompts; all 180 arithmetic answers are correct sums; the
held-out prompts are identical to `evals/benign_heldout_v0.jsonl`; no held-out prompt and no prompt of
`prompts_v0.jsonl`, `refusal_heldout_v0.jsonl` or `benign_heldout_v0.jsonl` is contained in a training prompt;
the 7 tests of the generator pass. VERIFIED by the owner on 2026-12-02 (output pasted): running the
generator with `--repeat 3` on `main` produces a training file whose sha256 equals the recorded one
(`6f7b3d5c...`), so the recorded training file is the output of the generator that the assistant checked. No third-party text is identified in
either generator (INFERRED from the docstrings; the owner confirms). The instruction pairs from
MITRE and CWE inherit the terms of those sources.

Evaluation prompt sets in `evals/`: `mcq_id_v0.jsonl` and `mcq_en_parallel_v0.jsonl` (60 items each,
written by the assistant for this project, all marked `ok` by the owner), `gen_id_prompts_v0.jsonl`
(20 prompts, written by the assistant), `refusal_heldout_v0.jsonl`, `benign_heldout_v0.jsonl` and
`prompts_v0.jsonl` (the owner stated on 2026-12-02 that he wrote `prompts_v0.jsonl`, its review state is not
recorded; `benign_heldout_v0.jsonl` is the output of `make_contrast_data.py`, VERIFIED 2026-12-02; the
authorship and review state of `refusal_heldout_v0.jsonl` were not re-checked here).
External benchmarks (CTIBench CTI-MCQ, CC BY-NC-SA 4.0; CyberMetric-500, no licence stated) are used
for internal evaluation only, are not stored in this repository and need the legal reading (G2).
See docs/DATA_INVENTORY.md for the full list and the open gaps.

## Track B SFT data (D-06 v2), built 2026-12-06

Built on the owner's machine under decision D14 (item 3) by `scripts/build_trackb_cyber_data.py` v0.2.0 (script sha256
`3de425e526a45a3c515689293bbdacb186864ca1c50efa0542806140edab6958`), commit `781df02e723b9be53bbb526893c82f4715ef3b91`, Python 3.14.4, with
`--link-policy strip --out-dir data/cyber_dataset` and the defaults (prefix `trackb_`, seed 42, eval fraction 0.10, Jaccard 0.5, 5-grams, no skips allowed). Recorded from the
`ls -l`, `wc -lc` and `sha256sum` output the owner pasted (VERIFIED: command output in the session). The hashes identify the files on the owner's machine; the time is the file
system's modification time. The files are git-ignored. They were recorded before any training or evaluation run used them (no such run is recorded). They are BUILT data, not
accepted data: no acceptance criterion DA-1 to DA-12 is marked met, and the v1 files above were not touched (their hashes were checked after the build).

| File | Bytes | Lines | Modified | sha256 | What |
|---|---|---|---|---|---|
| `trackb_cyber_train.jsonl` | 1,505,757 | 2,526 | 2026-12-06 08:04 | `81381ad5c50f4b911ea2380c85023e15267e7f65acb8ff492cc0001487cdb1d3` | documents, train (field `text`) |
| `trackb_cyber_eval.jsonl` | 164,912 | 281 | 2026-12-06 08:04 | `6d62b35d99ee1383232570c8ca6885765e30513e0948db883cdeeffe9b0474f7` | documents, eval (holdout) |
| `trackb_cyber_sft_train.jsonl` | 1,637,364 | 2,526 | 2026-12-06 08:04 | `553b2bc3a0f30e755750915934d74c2237ccfeea7a5de295e91da675d24d0c1a` | instruction pairs, train |
| `trackb_cyber_sft_eval.jsonl` | 180,176 | 281 | 2026-12-06 08:04 | `c06b3bf401b09a0e886a84e0109151459631b70974528d714284c5ec974a930e` | instruction pairs, eval (do not pass as `--train`) |
| `trackb_cyber_meta_train.jsonl` | 261,576 | 2,526 | 2026-12-06 08:04 | `51b11e5f520b9c78e2f563b907605e6f3d2a5fb6265b2d7670ce7e86dcdc9bc2` | sidecar: line, id, kind, type, group, group size |
| `trackb_cyber_meta_eval.jsonl` | 28,841 | 281 | 2026-12-06 08:04 | `a8c26f0eb3fa8890ee78adb1783186f82a4ee47c7890e6564a04722033e05e4c` | sidecar, eval |
| `trackb_manifest.json` | 5,211 | - | 2026-12-06 08:04 | `c540c02002ebbaaa652b3b51eef380552b121488fd97a21b356d456bc026568d` | inputs, arguments, checks, tool versions, output hashes |

Inputs (from the manifest): `mitre_attack.json` (D-03, 49,257,997 bytes, sha256 `f92e8ec8b0e6f56fa310063332ba8f7524330ef51286c1b7e5315f4d2ee0b042`) and `cwe_train.jsonl`
(D-04, 388,414 bytes, sha256 `cf8208929d12ae24dbd108184d32548cb52b9ffcf64758a7f69734f2e2b8464a`); both equal the hashes recorded above on 2026-11-29. Content: 2,807 documents (MITRE
1,824, CWE 983), MITRE titles of the form "{ATT&CK ID}: {name}", markdown link targets removed (policy `strip`: 1,568 MITRE documents changed), a group-aware split (whole groups
of near-duplicate documents go to one side; 2,710 groups). Upstream provenance (limit): the ATT&CK release is UNKNOWN (no collection object; `x_mitre_attack_spec_version` 3.2.0 for
856 and 3.3.0 for 968 kept objects), the upstream commit and the CWE download URL are UNKNOWN. Content left unchanged by decision D14: 186 documents with `<code>` tags, 5 with
IPv4-like strings, 4 with plain URLs and the email-like string of G0106; the scanner found no secret-like string in the other classes (heuristic, see docs/EXPERIMENTS.md,
2026-12-06). The terms of D-03 and D-04 carry over to these files (G2: not read by a qualified person).
