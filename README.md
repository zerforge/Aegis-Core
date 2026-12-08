# Aegis-Core

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research_Phase_2-orange.svg)](#)

*Read this in [Indonesian](README.id.md).*

**Aegis-Core** is an experimental open-source LLM research project focused on reproducible research, transparent evaluation, and safety-aware development. 

Our long-term vision is to develop a secure, locally-runnable AI assistant for Cyber Security & Red Teaming (Aegis-Sec). We operate on a **Foundation-First** principle: establishing a sound methodology, validating data pipelines, and measuring model behavior *before* pursuing advanced capabilities.

> **⚠️ Project Status:** Aegis-Core is a research artifact. The target product model (Track B) is currently **TRAINING BLOCKED — DATA VALIDATION IN PROGRESS**. Training remains blocked until all prerequisites (Phase 1 gate, G2 legal clearance, and dataset acceptance) are met. It is not a production-ready system.

## Current Phase & Development Status

The project is structured into two tracks. We strictly distinguish between what is *built*, *tested*, and *verified*.

| Track | Model | Status | Description |
|---|---|---|---|
| **Track A** | Aegis-Nano (v4/B1 17M, Model B 33.7M) | **IN PROGRESS** | Methodology lab. v4/B1 (17M params, 46.7M tokens) trained on CPU. Model B (33.7M params, 93.4M & 388.3M tokens) trained on Kaggle T4. Aegis-Sec v2 fine-tuning on Model B used CPU. |
| **Track B** | Qwen3-8B-Base | **TRAINING BLOCKED** | Target product model. Qwen3 is a *revisable working base* (Decision D3). Dataset D-06 v2 is **BUILT** and undergoing validation. Training is blocked until Phase 1 gate, G2 legal clearance, and dataset acceptance are met. |

## Architecture Overview

Aegis-Core separates the methodology lab (Track A) from the product model (Track B). The intended data flow for Track B is as follows:

```mermaid
graph TD
    Data[MITRE ATT&CK + CWE] --> Build(D-06 v2 Build)
    Build --> Dataset{Dataset Accepted?}
    Dataset -- No --> V[Validation In Progress]
    Dataset -- Yes --> SFT[D-06 v2 SFT Data]
    
    Base[Qwen3-8B-Base<br/>Revisable Working Base] --> P1{Phase 1 Gate Cleared?}
    
    SFT --> P1
    P1 -- Yes --> G2{G2 Legal Clearance?}
    P1 -- No --> Blocked[Training Blocked]
    
    G2 -- Yes --> Train[Aegis-Sec Training]
    G2 -- No --> Blocked
    
    Train --> Adapter[Aegis-Sec Adapter<br/>Not Yet Created]
    
    classDef default fill:#f9f9f9,stroke:#333,stroke-width:1px;
    classDef pending fill:#ffe0b2,stroke:#f57c00,stroke-width:1px;
    class V,Blocked,Adapter pending;
