# Aegis-Core

<p align="center">
  <img src="docs/assets/banner.svg" alt="Aegis-Core: foundation-first research toward a secure, locally runnable cyber security language model" width="100%">
</p>

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.14.4 tested](https://img.shields.io/badge/python-3.14.4%20tested-3776AB.svg)](requirements.txt)
[![Tests](https://github.com/zerforge/Aegis-Core/actions/workflows/tests.yml/badge.svg)](https://github.com/zerforge/Aegis-Core/actions/workflows/tests.yml)
[![Status: research artifact](https://img.shields.io/badge/status-research%20artifact-orange.svg)](#project-status)
[![Track B training: blocked](https://img.shields.io/badge/Track%20B%20training-blocked-red.svg)](#training-gates)

**Aegis-Core is an open research project working toward a secure, locally runnable AI assistant for defensive cyber security.** Before it claims any capability, it builds the evidence: gated development phases, evidence-labelled experiment logs, reproducible data builds and measured model behaviour.

Security-focused language models are easy to announce and hard to verify. Aegis-Core publishes its results together with their limits, its failures and its open questions, so that each claim can be checked.

> [!WARNING]
> **Research artifact, not a production system.** No model weights are published. Training of the product model (Track B) is blocked until its gates are met: the Phase 1 gate, the G2 legal review and acceptance of the training data. See [Training gates](#training-gates).

## Preview

<p align="center">
  <img src="docs/assets/preview.svg" alt="Terminal excerpt of recorded runs: 616 tests passed, the Track B data build, and the tokenizer dry run of the Track B training file" width="840">
</p>

## Key features

- **Evidence over claims.** Every experiment is logged in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) with its commands, numbers and limits. Statements carry labels such as VERIFIED, OBSERVED, INFERRED and UNKNOWN.
- **Gated development.** The [roadmap](docs/ROADMAP.md) defines phases with written exit gates. Decisions are recorded in [docs/DECISIONS.md](docs/DECISIONS.md), and a phase is not advanced while its gate is unmet.
- **Reproducible data pipelines.** Builds are deterministic and write manifests with input and output hashes. They use a group-aware train/eval split, near-duplicate and benchmark-overlap checks, and a content-hygiene scanner.
- **Safety-aware evaluation.** Evaluation covers six layers, including refusal and over-refusal on benign prompts, confabulation and contamination. The [threat model](docs/THREAT_MODEL.md) maps risks to NIST AI 600-1 and the OWASP LLM Top 10; this is a mapping, not a compliance claim.
- **A small lab model you can read.** Track A, Aegis-Nano, is a decoder-only Transformer written from scratch in PyTorch and covered by unit tests. It exists to validate methods cheaply, not to hold reliable domain knowledge.

## Project status

The project has two tracks. What is built, tested and verified is kept strictly apart.

| Track | Model | State | Notes |
| --- | --- | --- | --- |
| **A** | Aegis-Nano, 17.0M and 33.7M parameters | Methodology lab, in progress | The 17.0M models were trained on CPU (46.7M tokens seen). The 33.7M "Model B" was trained on a Kaggle T4 on up to about 388M tokens. Output is not fluent and no task benchmark is claimed. |
| **B** | Qwen3-8B-Base (pinned revision), adapted with QLoRA | **Training blocked** | Working base under decision D3, open to revision. The Track B data set (D-06 v2: 2,807 MITRE ATT&CK and CWE documents, 2,526 train and 281 eval) is built and being validated. The training script has passed a dry run and a smoke test (model loaded, adapter wired, one real batch checked, no training step). |

Measured so far, each with the limits stated in the linked log:

- **Memorization test (gate G1) passed on the model trained on the 388M-token corpus (Model B):** train and eval loss differ by 0.0129 nat at N=500, with a positive control ([threat model](docs/THREAT_MODEL.md)). An aggregate gap does not rule out memorization of rare strings.
- **Base-model behaviour before tuning (Qwen3-8B-Base):** 0 of 30 benign prompts refused and 51 of 54 English harmful prompts refused, from one run with a marker heuristic that gives a lower bound ([docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)).
- **Track B data build:** all hard checks pass (unique prompts, no cross-split near-duplicates at Jaccard 0.5, no skipped objects), and the hygiene scan found no secret-like strings in the classes it covers. The scanner is heuristic.

## Tech stack

| Area | Technology |
| --- | --- |
| Language and tests | Python 3.14.4 (tested), pytest 9.2.0 |
| Track A model | PyTorch 2.14.1 (CPU build), NumPy, byte-level BPE tokenizer (`tokenizers` 0.23.3, vocabulary 16,384) |
| Data tooling | PyArrow, `huggingface_hub`, deterministic scripts in [`scripts/`](scripts) |
| Track B adaptation | Qwen3-8B-Base, QLoRA with `transformers` 5.20.2, `trl` 1.19.0, `peft` 0.21.2 and `bitsandbytes` 0.50.2, as observed on a Kaggle T4 |
| Compute | Local CPU for Track A and data work, Kaggle T4 for GPU runs ([runbook](docs/KAGGLE_RUNBOOK.md)) |

## Quick start

Requires Python 3.14 (the version the project is tested with) and Git. Other versions are untested.

```bash
git clone https://github.com/zerforge/Aegis-Core.git
cd Aegis-Core
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest tests/test_model.py -q
```

This installs the CPU-only PyTorch build pinned in [requirements.txt](requirements.txt) and runs the Aegis-Nano model tests on small synthetic inputs. Run the whole suite with `python -m pytest -q`.

> [!NOTE]
> GitHub Actions runs the full suite (`python -m pytest -q`) on a clean checkout, without the local `data/` directory, using Python 3.14.4 and the pinned requirements. The first run, on 2026-12-10, passed 616 tests. CI covers unit tests on small synthetic inputs only: it does not load model weights, use a GPU or read the real training data, and a passing run says nothing about model quality or the data gates. Test counts quoted elsewhere in the documentation are dated runs, not guarantees.

The data pipelines need source files that are not in this repository (`data/` is ignored by Git). [DATA.md](DATA.md) explains where each source comes from, how it is pinned and which terms apply. The Track B build and the tokenizer dry run shown above are described in [docs/DATA_DESIGN_TRACK_B.md](docs/DATA_DESIGN_TRACK_B.md) and [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Architecture and roadmap

Track A validates methods cheaply. Track B applies them to a larger open base model once the gates allow it.

```mermaid
flowchart TB
  subgraph A["Track A: Aegis-Nano (methodology lab)"]
    direction LR
    A1["Tokenizer and<br/>data pipeline"] --> A2["Train 17.0M and<br/>33.7M models"] --> A3["Evaluate: loss, memorization,<br/>SFT behaviour"]
  end
  subgraph B["Track B: product model"]
    direction LR
    D["MITRE ATT&CK<br/>and CWE"] --> S["D-06 v2 build<br/>and checks"] --> V["Data<br/>accepted?"] --> P1["Phase 1<br/>gate"] --> G2["G2 legal<br/>review"] --> T["Aegis-Sec<br/>training"] --> R["Adapter and<br/>evaluation"]
    Base["Qwen3-8B-Base<br/>working base"] --> P1
  end
  A3 -. "methods validated at small scale" .-> D

  classDef done fill:#dcfce7,stroke:#16a34a,color:#14532d;
  classDef wip fill:#ffedd5,stroke:#ea580c,color:#7c2d12;
  classDef blocked fill:#fee2e2,stroke:#dc2626,color:#7f1d1d;
  classDef notyet fill:#f1f5f9,stroke:#94a3b8,color:#334155;
  class A1,A2,A3,D,S,Base done;
  class V wip;
  class P1,G2 blocked;
  class T,R notyet;
  style A fill:#f8fafc,stroke:#cbd5e1,color:#334155
  style B fill:#f8fafc,stroke:#cbd5e1,color:#334155
```

Green is built, orange is in progress, red is a gate that is not met, grey is not started. Nothing downstream of a red gate is built.

### Training gates

| Gate | What it requires | State |
| --- | --- | --- |
| Phase 1 gate | The fixed evaluation suite runs end to end, a base-model comparison report exists and the base model's licence has been read | Not met |
| G2 | The weights licence is decided and a qualified person has done a legal review | Not met |
| Phase 2 gate | Sources audited, train/eval split with near-duplicate and contamination checks | In progress: acceptance criteria are being checked one by one |

The full phase list, with exit gates, is in [docs/ROADMAP.md](docs/ROADMAP.md). State as of 2026-12-09.

### Documentation map

| Topic | Where |
| --- | --- |
| Roadmap, phases and gates | [docs/ROADMAP.md](docs/ROADMAP.md) |
| Decisions and their dates | [docs/DECISIONS.md](docs/DECISIONS.md) |
| Experiment log | [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) |
| Threat model and release gates | [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md) |
| Data provenance, inventory and Track B data design | [DATA.md](DATA.md), [docs/DATA_INVENTORY.md](docs/DATA_INVENTORY.md), [docs/DATA_DESIGN_TRACK_B.md](docs/DATA_DESIGN_TRACK_B.md) |
| Governance and validation plan | [docs/GOVERNANCE.md](docs/GOVERNANCE.md), [docs/VALIDATION_PLAN.md](docs/VALIDATION_PLAN.md) |
| Model card for Aegis-Nano | [MODEL_CARD.md](MODEL_CARD.md) |
| Running on Kaggle | [docs/KAGGLE_RUNBOOK.md](docs/KAGGLE_RUNBOOK.md), [docs/KAGGLE_TRAIN_QLORA.md](docs/KAGGLE_TRAIN_QLORA.md) |

## Intended use and scope

> [!IMPORTANT]
> The project targets defensive and analytical use and support for authorised testing. It does not aim to produce working exploits or malware. It makes no claim of being compliant, certified or production ready; a framework is only ever described as "mapped to" with the evidence shown.

## Contributing

Review is welcome at this early stage. The most useful issues identify a reproducible bug, a missing test, a data-provenance concern or a concrete improvement. Please include your environment and the steps to reproduce, and do not post private data or credentials.

Keep changes small enough to review and back them with tests or evidence where practical. Loss curves, parameter counts and a successful run are not proof that a model has become more capable.

## License

The source code is licensed under the [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)). The license covers source code only. No model weights are distributed from this repository, and dataset-derived artifacts are not covered by it. Training data is subject to its own terms, described in [DATA.md](DATA.md); their legal review is still open (gate G2) and nothing here is legal advice. MITRE ATT&CK® and CWE™ are trademarks of The MITRE Corporation.

---

Aegis-Core is built in public, one verifiable step at a time. The aim is to make the engineering and the evidence visible as the project grows, and not to claim results that have not been demonstrated.
