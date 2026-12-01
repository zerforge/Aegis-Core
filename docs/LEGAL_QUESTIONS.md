# Licence facts and questions for a qualified reader (G2) - DRAFT

Status: DRAFT prepared on 2026-11-29 for the owner to hand to a qualified legal reader. It states
what the project records about each licence and what it needs answered. It is NOT legal advice and
draws no legal conclusion. Facts are REPORTED (as written in the project documents or read from
model and dataset cards by the assistant on 2026-11-28; the licence texts themselves were not read
for this page) unless marked otherwise.

## A. What the project records

| Item | Role in the project | Licence or terms as recorded | Recorded in |
|---|---|---|---|
| Project code | the repository | Apache License 2.0 (`LICENSE`); `NOTICE` holds only the project copyright line | LICENSE, NOTICE |
| Project weights | none published | undecided (D10) | MODEL_CARD.md, THREAT_MODEL.md |
| FineWeb-Edu `sample-10BT` | Track A training and evaluation text | ODC-By 1.0; derived from Common Crawl, subject to Common Crawl Terms of Use | DATA.md |
| FineWeb-2 `ind_Latn` | Track A training and evaluation text | ODC-By 1.0, subject to Common Crawl Terms of Use | DATA.md |
| MITRE ATT&CK Enterprise (STIX) | fine-tuning text, instruction pairs, cyber evaluation split | "royalty-free licence for research and commercial use, copyright designation required in copies" | DATA.md |
| CWE (file `cwec_v5.0.xml`) | same as above | "free for research, development and commercial purposes under CWE Terms of Use" | DATA.md |
| Project-written sets (refusal, contrast, MCQ, generation prompts) | training and evaluation | project-generated or assistant-written for the project; no third-party text identified (INFERRED, owner confirms) | DATA.md, EXPERIMENTS.md |
| CTIBench CTI-MCQ | internal evaluation only, not stored in the repository | CC BY-NC-SA 4.0 (dataset card) | EXPERIMENTS.md, DATA.md |
| CyberMetric-500 | internal evaluation only, not stored in the repository | no licence stated in its repository | EXPERIMENTS.md, DATA.md |
| Olmo-3-1025-7B | Track B candidate | Apache 2.0 (model card); the card also warns about harmful content and mentions research and educational use, wording not verified | ROADMAP.md |
| Qwen3-8B-Base | Track B candidate | Apache 2.0 (model card) | ROADMAP.md |

Known facts about the data (REPORTED, DATA.md): both web corpora may contain copyrighted text,
personal information and bias; the dataset licence "does not clear the rights of every underlying
page"; FineWeb-2 does not anonymize phone numbers; memorization of training data was not tested.

## B. Questions

Each question names the decision it blocks.

| # | Question | Blocks |
|---|---|---|
| Q1 | May weights fine-tuned on ODC-By web text plus MITRE/CWE text be released under a permissive licence (Apache 2.0 or MIT)? Which attribution and notice duties pass to the weights? | D10 (weights licence), release (Phase 8) |
| Q2 | The project brief asked for MIT or Apache 2.0 data; the web corpora are ODC-By with Common Crawl terms. Is that mismatch acceptable, and under what conditions? | THREAT_MODEL R5, Phase 2 |
| Q3 | What does the MITRE ATT&CK copyright and licence statement require when derived weights or text pairs are shared? What exact notice text must accompany them? Same question for the CWE Terms of Use. | NOTICE content, release |
| Q4 | Does using CTIBench (CC BY-NC-SA 4.0) only for internal evaluation, and publishing aggregate scores, comply with NC and SA? May aggregate scores appear in a public model card? | model card, public reports |
| Q5 | CyberMetric states no licence. May it be used for internal evaluation, and may aggregate scores be published? | model card, public reports |
| Q6 | Are Olmo 3 and Qwen3-8B-Base, as an Apache 2.0 base, free of additional use restrictions in their cards or accompanying terms (including the Olmo card note about research and educational use)? Do the Apache notice and attribution duties apply to a fine-tuned derivative? | D3 acceptance, Phase 3 |
| Q7 | Common Crawl Terms of Use: what do they require of a model trained on web text from Common Crawl, and of its release? | Q1, release |
| Q8 | Personal data: FineWeb-2 leaves phone numbers and other personal data likely present. Do Indonesian personal data protection rules (for example UU No. 27 Tahun 2022) or other laws apply to training on this data, and to a released model that may memorise it? | Phase 2, release |
| Q9 | The EU AI Act (THREAT_MODEL R5 notes the general-purpose model obligations): does it apply to an open-source release by an individual, and which duties follow? | release (Phase 8) |
| Q10 | The project works on cyber-security and red-team support within the scope of D2 (no working exploits or malware). Are there export-control, dual-use or computer-misuse considerations for releasing such a model or its weights? | D2, Phase 5 to 8 |
| Q11 | What should `NOTICE` and the model card state about training data (attribution lines, the "may contain copyrighted text" caveat, a take-down contact)? | release |
| Q12 | The project avoids the words "compliant", "certified" and "production ready" (G6). Is the planned wording "mapped to <framework> with evidence" acceptable? | public claims |

## C. What to hand over

The repository files LICENSE, NOTICE, DATA.md, docs/DATA_INVENTORY.md, docs/BAKEOFF_REPORT.md,
MODEL_CARD.md and this page; the dataset and model card pages named above (the reader should read
the originals, not the project's summaries); and the owner's intended release plan (whether weights
are published, under which licence, and for which audience), which is not yet decided.

## D. Open items on the project side

1. The owner decides the weights licence (D10) and the release intent; the reader's answers depend on it.
2. The licence texts and the Olmo card note were not read in full by the assistant.
3. G2 is not met until a qualified person has answered Q1 to Q12 (or the owner narrows the list) and
   the answers are recorded here.
4. Documentation gap: THREAT_MODEL.md cites decisions D9 (code licence) and D10 (weights licence),
   but docs/DECISIONS.md lists D1 to D6 only. The owner should record D9 and D10 there (or say
   where they were decided) before the reader relies on them.
