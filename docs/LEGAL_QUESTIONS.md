# Licence facts and questions for a qualified reader (G2) - DRAFT

Status: DRAFT prepared on 2026-11-29 (section A2 and section B2 added on 2026-12-02) for the owner to hand to a qualified legal reader. It states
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

## A2. Facts read from the original pages on 2026-12-02 (REPORTED, not legal advice)

Read by the assistant through its fetch tool, which returns extracted text; the quotes below are as that tool
returned them. The reader should read the live pages, which can change. The Apache 2.0 licence text itself was not read.

- Qwen3-8B-Base (huggingface.co/Qwen/Qwen3-8B-Base): the licence field is "apache-2.0". The card contains no
  sentence on terms of use, usage restrictions or intended use. The file list of the `main` branch has no LICENSE
  or NOTICE file.
- Olmo-3-1025-7B (huggingface.co/allenai/Olmo-3-1025-7B): the licence field is "apache-2.0". The card says "The code
  and model are released under Apache 2.0.", "This model is licensed under Apache 2.0." and "It is intended for
  research and educational use in accordance with Ai2's Responsible Use Guidelines." It also says models like this
  "can easily be prompted by users to generate harmful and sensitive content", and that the models are trained on
  the Dolma 3 dataset. The file list of the `main` branch has no LICENSE or NOTICE file.
- Ai2 Responsible Use Guidelines (allenai.org/responsible-use, the page the Olmo card links): "you" is defined as
  "any user of the Ai2 Tools" (Ai2's models, datasets, APIs and applications). The page says "Except for Research Use,
  the Ai2 Tools may not be used for any of the disallowed use cases below." The disallowed categories, described as
  "illustrative and not exhaustive", include violence and threats, antisocial and antidemocratic uses, deceit,
  attacks on security or privacy (examples named: creating malicious code or malware, spearphishing, model attacks to
  extract personal information), unsafe unsupervised uses and decision-making. It also says "These Guidelines do not
  restrict the use of the Ai2 Tools for the sole purpose of scientific research and development", that Ai2 "reserves
  the right to terminate access for harms that are not listed at our sole discretion", and that Ai2 may "update or
  modify these Guidelines at any time". The page does not say whether the Guidelines are binding terms of the
  licence, and does not address commercial use, redistribution or fine-tuned derivatives.

Why this matters to the questions: the guidelines have a security category, and this project builds cyber-security
and red-team support (D2) on a base whose card points to them (Q6, Q10). No such reference was found on the
Qwen3-8B-Base card. Neither repository ships a licence file, only the metadata field (Q6, Q11).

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

## B2. Which questions block what (assistant's proposal; the owner decides the order)

| Gate or phase | Questions | Note |
|---|---|---|
| Phase 1 gate element "licence of the chosen base read" (BAKEOFF_REPORT, Gate status) | Q6 | Q6 gains two parts from section A2: (i) do the Ai2 Responsible Use Guidelines bind a fine-tuned derivative or its users, and does a cyber-security red-team model fall under the "attacks on security or privacy" category; (ii) neither repository has a licence file, which text and notice must accompany a derivative |
| Internal evaluation and any published scores | Q4, Q5 | needed before aggregate scores appear in a public report or model card |
| Scope of the project itself (D2), Phases 5 to 8 | Q10 | read together with Q6(i) |
| Phase 2 (data and licences) | Q2, Q8 | |
| Release (Phase 8) | Q1, Q3, Q7, Q9, Q11, Q12 | depend on the weights licence and release plan (D10), which are undecided |

If the reader has limited time, Q6 is the question that the Phase 1 gate waits for.

## C. What to hand over

A cover note for the reader is docs/LEGAL_HANDOFF.md.

The repository files LICENSE, NOTICE, DATA.md, docs/DATA_INVENTORY.md, docs/BAKEOFF_REPORT.md,
MODEL_CARD.md and this page; the dataset and model card pages named above (the reader should read
the originals, not the project's summaries); and the owner's release plan as stated on 2026-12-02 (a statement of
intent, not a decision; DECISIONS.md, D10): the weights are not published (private); the long-term intent is
open source, possibly on Hugging Face; if released, limited (gated) access is being considered because of the
cyber-security focus (THREAT_MODEL S5); the licence of the weights is undecided.

## D. Open items on the project side

1. The owner decides the weights licence (D10) and the release; the reader's answers depend on it. The intent
   stated on 2026-12-02 is recorded in section C and in D10; the decision itself is still open.
2. The licence texts (Apache 2.0, MITRE and CWE terms, CC BY-NC-SA 4.0, Common Crawl Terms of Use) were not read in full by the assistant. The two model cards and the Ai2 Responsible Use Guidelines page were read on 2026-12-02 (section A2).
3. G2 is not met until a qualified person has answered Q1 to Q12 (or the owner narrows the list) and
   the answers are recorded here.
4. D9 (code licence) and D10 (weights licence), cited by THREAT_MODEL.md, were recorded in docs/DECISIONS.md on
   2026-12-02 from the owner's statement, both PROPOSED. The owner should write ACCEPTED with a date on D9 if it
   stands, and decide D10, before the reader relies on them.
