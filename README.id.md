# Aegis-Core

*Read this in [English](README.md).*

**Aegis-Core** adalah proyek riset LLM *open-source* eksperimental yang berfokus pada riset yang dapat direproduksi, evaluasi transparan, dan pengembangan yang aman.

Visi jangka panjang kami adalah membangun asisten AI lokal untuk Keamanan Siber & *Red Teaming* (Aegis-Sec). Kami memegang prinsip **Foundation-First**: membangun metodologi dan memvalidasi data sebelum mengejar fitur canggih.

> **⚠️ Status Proyek:** Aegis-Core adalah artefak riset. Model target (Track B) saat ini **TRAINING BLOCKED — DATA VALIDATION IN PROGRESS**. Pelatihan tetap diblokir hingga semua prasyarat (Gate Fase 1, izin hukum G2, dan penerimaan dataset) terpenuhi. Ini bukan sistem yang siap produksi.

## Fase Saat Ini & Status Pengembangan

Proyek ini dibagi menjadi dua jalur (Track). Kami membedakan secara tegas antara status *BUILT* (Dibangun), *TESTED* (Diuji), dan *VERIFIED* (Terverifikasi).

| Track | Model | Status | Deskripsi |
|---|---|---|---|
| **Track A** | Aegis-Nano (v4/B1 17M, Model B 33.7M) | **IN PROGRESS** | Laboratorium metodologi. v4/B1 (17M parameter, 46.7M token) dilatih di CPU. Model B (33.7M parameter, 93.4M & 388.3M token) dilatih di Kaggle T4. Fine-tuning Aegis-Sec v2 pada Model B menggunakan CPU. |
| **Track B** | Qwen3-8B-Base | **TRAINING BLOCKED** | Model produk target. Qwen3 adalah *revisable working base* (Keputusan D3). Dataset D-06 v2 sudah **BUILT** dan sedang divalidasi. Pelatihan diblokir hingga Gate Fase 1, izin hukum G2, dan penerimaan dataset terpenuhi. |

## Ringkasan Arsitektur

Aegis-Core memisahkan laboratorium metodologi (Track A) dari model produk (Track B). Alur data untuk Track B adalah sebagai berikut:

```mermaid
graph TD
    Data[MITRE ATT&CK + CWE] --> Build(D-06 v2 Build)
    Build --> Dataset{Dataset Diterima?}
    Dataset -- Belum --> V[Validasi Sedang Berjalan]
    Dataset -- Ya --> SFT[D-06 v2 SFT Data]
    
    Base[Qwen3-8B-Base<br/>Revisable Working Base] --> P1{Gate Fase 1 Lulus?}
    
    SFT --> P1
    P1 -- Ya --> G2{Izin Hukum G2?}
    P1 -- Belum --> Blocked[Pelatihan Diblokir]
    
    G2 -- Ya --> Train[Pelatihan Aegis-Sec]
    G2 -- Belum --> Blocked
    
    Train --> Adapter[Adapter Aegis-Sec<br/>Belum Dibuat]
    
    classDef default fill:#f9f9f9,stroke:#333,stroke-width:1px;
    classDef pending fill:#ffe0b2,stroke:#f57c00,stroke-width:1px;
    class V,Blocked,Adapter pending;
