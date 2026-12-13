# 07 — Data Factory, Corpus Audit & Licensing Provenance

**Golden Rule:** *Publicly downloadable on Hugging Face does NOT mean commercially usable or legally clean.* Every dataset entering OMEGA passes a mandatory license gate and is logged in `datasets/MANIFEST.parquet`.

---

## 1. Audited Candidate Data Sources

| Dataset | Canonical Source | Owner | License | Commercial Use | Attribution / Restrictions | Quality & Role |
|---|---|---|---|---|---|---|
| **FineWeb-Edu** | `HuggingFaceFW/fineweb-edu` | Hugging Face | **ODC-BY 1.0** | Yes (subject to CC ToU) | Attribution required; Common Crawl Terms of Use apply. | **Tier-1 Core English** (1.3T educational tokens; sample top score ≥3 for 350M/1B). |
| **FineMath (3+ / 4+)** | `HuggingFaceTB/finemath` | Hugging Face | **ODC-BY 1.0** | Yes (subject to CC ToU) | Attribution + Common Crawl ToU. | **Tier-1 Math** (34B–54B step-by-step math reasoning tokens). |
| **Dolma (v1.7 / Dolmino)** | `allenai/dolma` | AllenAI (AI2) | **ODC-BY 1.0** (sub-corpora vary, e.g., CC-BY-SA) | Mostly Yes (filter sub-licenses!) | Must check per-subset license (exclude NC/restricted subsets). | **Tier-1 Web/Academic/Books** (PeS2o, Wiki, StackExchange). |
| **The Stack v2 (Dedup)** | `bigcode/the-stack-v2-dedup` | BigCode / ServiceNow | **Per-repo OSS licenses** | **Filter to MIT / Apache-2.0 / BSD only!** | Must honor opt-out list; exclude GPL/AGPL if avoiding copyleft risk. | **Tier-1 Code** (Rust, Python, TypeScript, SQL, Shell). |
| **Wikipedia (EN + HI)** | `wikimedia/wikipedia` | Wikimedia Foundation | **CC-BY-SA 4.0** | Yes | Attribution + ShareAlike (note: model weights vs dataset redistribution nuances). | **Tier-1 Factual / Hindi Anchor**. |
| **Project Gutenberg / PG-19** | `gutenberg.org` | Public Domain (US) | **Public Domain** | Yes | Verify non-US copyright where applicable; strip boilerplate headers. | **Tier-2 Narrative / Long-Context**. |
| **Sangraha / AI4Bharat Indic** | `ai4bharat/sangraha` | AI4Bharat | **CC-BY 4.0** (verified splits) | Yes | Attribution required; check split-level metadata. | **Tier-1 Hindi (Devanagari) & Indic**. |
| **Nemotron Pretraining/Posttraining** | `nvidia/Nemotron-Pretraining-*` | NVIDIA | **CC-BY 4.0 / OpenMDW** | Yes | Verify exact HF card per subset; synthetic Q&A & fresh code. | **Tier-1 High-Density Mid-Training & SFT**. |
| **arXiv (Open-Access)** | `arxiv.org` | Authors | **Per-paper (filter CC-BY / CC0 only)** | Only CC-BY / CC0 papers! | **NEVER scrape all of arXiv**—most papers use arXiv non-exclusive license, not CC-BY. | **Tier-2 STEM / Technical**. |

## 2. Recommended Pretraining Data Mixture (OMEGA-350M / 1B)

- **Stage 1 — General Pretraining (85% of tokens):** 48% FineWeb-Edu (score ≥3), 20% Code (The Stack v2 permissive: Python, Rust, JS/TS, C, Bash), 15% Hindi + Hinglish (Sangraha Verified + Wikipedia-HI + curated Romanized Hindi), 10% FineMath-3+, 7% Wikipedia-EN + Dolma Books/PeS2o.
- **Stage 2 — WSD Cooldown / High-Density Anneal (Final 15% of tokens):** 35% FineMath-4+ & execution-verified synthetic math, 30% High-quality verified code + docstrings, 20% Nemotron/synthetic factual Q&A & reasoning, 15% Clean Hindi/Hinglish instruction & dialogue.

## 3. Twelve-Stage Rust-First Data Factory Pipeline (`crates/omega-data`)

1. **Dataset Downloader:** Streaming Hugging Face Hub / S3 Parquet fetcher with resumable byte-range downloads and SHA-256 verification.
2. **Dataset Validator:** Schema validation (Apache Arrow), UTF-8 integrity check, empty/corrupt record rejection.
3. **Content Cleaner:** Boilerplate/HTML stripping, Unicode NFKC normalization (text only, skipped for code), control-character removal.
4. **Language Classifier:** FastText (`lid.176.bin`) + custom Hinglish script/n-gram detector tagging `en`, `hi_deva`, `hi_latn`, `code`.
5. **Quality Filter:** Heuristic filters (Gopher/C4/FineWeb rules: symbol ratio, line repetition, word length) + lightweight FastText/DeBERTa educational quality scorer.
6. **Exact Deduplicator:** Blake3 256-bit document & paragraph hashing in Rust (`DashMap` / RocksDB).
7. **Near-Deduplicator:** 128-perm MinHash-LSH (5-gram shingles, Jaccard ≥0.8) implemented in Rust (or Hugging Face `Datatrove` for distributed runs).
8. **PII & Sensitive-Data Filter:** Compiled Aho-Corasick + Regex scrubber removing emails, phone numbers, Aadhaar/PAN/SSN patterns, API keys, and private IPs.
9. **Copyright & License Gate:** Automated metadata policy check blocking any shard lacking an approved SPDX license tag.
10. **Tokenizer Pipeline:** Multi-threaded Rust `tokenizers` encoding directly into packed `uint16` `.bin` shards with `eos` separators.
11. **Dataset Manifest Generator:** Emits immutable `manifest.json` + `MANIFEST.parquet` (URL, owner, license, commit/revision, date, dedup ratio, token count, SHA-256).
12. **Leak-Proof Train/Val/Test Splitter:** Document-cluster-aware splitting + 13-gram decontamination against all OMEGA evaluation benchmarks.

### Tooling Benchmark Decision
- **Primary (Local / Single-Node):** **Rust Polars + Apache Arrow + DataFusion + Parquet** (fast, zero-cost, fits on 16–32 GB RAM machines).
- **Secondary (Large-Scale Distributed):** **Hugging Face `Datatrove`** (Apache 2.0, Python/Rust hybrid) for multi-TB web crawls. Skip **NVIDIA NeMo Curator** unless running on multi-GPU A100/H100 clusters (heavy RAPIDS/cuDF GPU dependency).
