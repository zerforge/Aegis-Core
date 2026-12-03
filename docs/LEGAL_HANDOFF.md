# Cover note for a legal reader (G2) - DRAFT

Status: DRAFT prepared on 2026-12-02 for the owner to send together with docs/LEGAL_QUESTIONS.md. It is a
cover note, not legal advice and not a legal conclusion. Nothing here has been reviewed by a lawyer. Items
Jurisdiction, audience, geographic reach and contact were filled in on 2026-12-03 from the owner's
statement; no [OWNER] marker remains, but the owner should still go through the checklist in section 8
before the note is sent.

## 1. What the project is

Aegis-Core is an open-source project that fine-tunes an open 7B to 8B base model for cyber-security
support. The scope (decision D2, accepted 2026-11-25) is defensive and analytical use and support for
authorised testing; working exploits and malware are out of scope. The project code is public under the
Apache License 2.0. No model weights are published; they are private.

Jurisdiction: Indonesia (the owner's statement of 2026-12-03). Intended audience of any release:
cyber-security researchers, open-source developers and IT professionals (same statement). Geographic
reach of that audience: global, but focused mainly on Indonesia and Southeast Asia (the owner's statement
of 2026-12-03). Q8 (personal data), Q9 (EU AI Act) and Q10 (export control, dual use) depend on it; users
outside Indonesia, for example in the EU, are therefore possible.

## 2. What is asked, in order of priority

The full list is Q1 to Q12 in docs/LEGAL_QUESTIONS.md (section B); section B2 there shows which question
blocks which decision. If time is limited:

1. Q6 first. It is the only question the current development gate waits for ("licence of the chosen base
   read"). It asks whether the two candidate base models carry restrictions beyond Apache 2.0, including
   the Ai2 Responsible Use Guidelines that the Olmo card points to.
2. Then Q4 and Q5 (use of CTIBench and CyberMetric for internal evaluation and for publishing aggregate
   scores) and Q10 (cyber-security scope and dual use).
3. Then the questions about the data and a possible release: Q1, Q2, Q3, Q7, Q8, Q9, Q11, Q12.

## 3. Release plan, as stated by the owner on 2026-12-02 (intent, not a decision)

The weights are not published. The long-term intent is open source, possibly on Hugging Face. If the
weights are released, limited (gated) access is being considered because of the cyber-security focus
(THREAT_MODEL S5). The licence of the weights is undecided (DECISIONS.md, D10).

## 4. Files to read

The repository is public: https://github.com/zerforge/Aegis-Core

| File | What it holds |
|---|---|
| docs/LEGAL_QUESTIONS.md | the questions (B), the licence facts the project records (A), facts read from the original model-card and guideline pages on 2026-12-02 (A2), priorities (B2) |
| DATA.md | every dataset the project uses, with licence, size and file hashes |
| docs/DATA_INVENTORY.md | the inventory of data and the gaps that are still open |
| docs/BAKEOFF_REPORT.md | why these base models were compared, and the evidence |
| MODEL_CARD.md | the model card in its current draft |
| LICENSE, NOTICE | the code licence and the notice file |
| docs/DECISIONS.md | D9 (code licence, accepted 2026-12-03) and D10 (weights licence and release, still proposed) |
| docs/THREAT_MODEL.md | risk R5 (copyright and licence), S5 (release) and S7 (legal) |

## 5. Original sources to read (not the project's summaries)

| Source | Address |
|---|---|
| Qwen3-8B-Base model card | https://huggingface.co/Qwen/Qwen3-8B-Base |
| Olmo-3-1025-7B model card | https://huggingface.co/allenai/Olmo-3-1025-7B |
| Ai2 Responsible Use Guidelines | https://allenai.org/responsible-use |
| MITRE ATT&CK Terms of Use | https://attack.mitre.org/resources/legal-and-branding/terms-of-use/ |
| CWE Terms of Use | https://cwe.mitre.org/about/termsofuse.html |
| Common Crawl Terms of Use | https://commoncrawl.org/terms-of-use |
| FineWeb-Edu dataset card | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu |
| FineWeb-2 dataset card | https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 |
| CTIBench dataset card | https://huggingface.co/datasets/AI4Sec/cti-bench |
| CyberMetric repository | https://github.com/cybermetric/CyberMetric |
| Apache License 2.0 | https://www.apache.org/licenses/LICENSE-2.0 |
| ODC-By 1.0 | https://opendatacommons.org/licenses/by/1-0/ |
| CC BY-NC-SA 4.0 | https://creativecommons.org/licenses/by-nc-sa/4.0/ |

Which addresses were opened: on 2026-12-02 the assistant read the two model cards, the Ai2 page and a page
that links to the Common Crawl terms; it found the ATT&CK and CWE terms pages by search. The FineWeb,
CTIBench, CyberMetric, Apache, ODC-By and CC addresses come from the project's own records or are the
standard addresses of those texts, and were not opened. The licence texts themselves were not read in full
by the assistant. Pages can change; the reader should read the live versions.

## 6. What the project does not claim

- It draws no legal conclusion and has no legal review; gate G2 stays NOT MET until a qualified person has
  answered, or the owner has narrowed the list and recorded why.
- The CTIBench and CyberMetric files are not stored in the repository and must not be sent; the reader
  should read their original pages.
- The project avoids the words "compliant", "certified" and "production ready" (Q12 asks about the wording
  it plans to use instead).

## 7. How to answer

Any form is fine. For each question it helps to have: the answer, the conditions or assumptions behind it,
the jurisdiction it is given for, and what further facts would change it. The owner records the answers
verbatim in docs/LEGAL_QUESTIONS.md. Contact: the repository's issue tracker, https://github.com/zerforge/Aegis-Core/issues (the owner's
statement of 2026-12-03). The tracker is public, so confidential material should not be posted there.

## 8. Before sending (checklist for the owner)

1. Jurisdiction, audience, geographic reach and contact were filled in on 2026-12-03; check that all
   four are still right.
2. Decide whether to send Q1 to Q12 in full or a narrowed list; record the reason if narrowed.
3. Open each address in section 5 once.
4. Check that the weights are still not published and the release intent in section 3 still holds.
5. Decide the order of the questions if the reader can answer only some (section 2 is the assistant's
   proposal).
