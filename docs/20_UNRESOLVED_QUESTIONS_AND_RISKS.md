# 20 — Unresolved Questions, Key Risks & Repository Discovery Ledger

---

## 1. Unresolved Questions Requiring Live Verification Before Execution

| # | Question | Why It Matters | How to Resolve (Phase 0) |
|---|---|---|---|
| **U-1** | What is the *actual* live TPU v5e-8 queue wait time and weekly allowance on the project owner's Kaggle account? | If TPU queues exceed 2–4 hours routinely, pretraining `OMEGA-1B` on Kaggle becomes operationally painful. | Complete Kaggle identity verification and run 3 timed TPU v5e-8 smoke jobs across different UTC hours. |
| **U-2** | Does Muon maintain its ~1.5x–2.0x advantage over AdamW on TPU v5e-8 BF16 with `OMEGA-350M`'s 49K vocab and Hindi/Code mix? | Newton-Schulz iterations run in BF16/FP32; XLA fusion efficiency must be measured, not assumed. | Run a 500M-token head-to-head ablation on `OMEGA-100M` (Muon vs AdamW) on TPU v5e-8. |
| **U-3** | What is the exact Oracle Cloud Always-Free ARM A1 capacity availability in the owner's home region? | ARM A1 (4 OCPU / 24 GB RAM) is ideal for Rust builds + Postgres/`pgvector` + Redis, but free-tier capacity can be region-constrained. | Provision Oracle Cloud instance in Phase 0; fallback to x86 micro VM + GitHub Actions for Rust builds. |
| **U-4** | What is the exact real-world throughput gap between `mistral.rs` and `llama.cpp` for `OMEGA-350M/1B` on target local hardware? | Determines which engine is the default production backend inside `omega-serve`. | Benchmark both engines on identical GGUF/ISQ weights (TTFT, decode tok/s, peak RAM). |
| **U-5** | Which specific Indic/Hinglish open corpora pass strict commercial license review for the 15–20% multilingual split? | Hinglish web text is notoriously noisy and often lacks clean license metadata. | Audit AI4Bharat Sangraha verified splits + Wikipedia-HI + synthetic Qwen3/Nemotron Hinglish translations. |

## 2. Top Technical & Strategic Risks

1. **Kaggle Policy / Quota Shifts (High Impact):** Kaggle retired the P100 in Sep 2026 and periodically adjusts free TPU/GPU quotas. *Mitigation:* Keep training code 100% cloud-agnostic (Docker + standard PyTorch/JAX) so migration to RunPod/Vast/Colab/GCP takes <1 hour.
2. **Scope Creep into Premature Complexity (High Probability):** Attempting MoE, custom CUDA kernels, Rust pretraining, or RL/GRPO before a dense baseline converges cleanly. *Mitigation:* Enforce Phase 0–4 exit gates strictly.
3. **Synthetic Data Collapse / Hallucination Amplification (Medium–High Impact):** Training on unverified teacher CoT degrades factual accuracy. *Mitigation:* Mandate executable verifiers (SymPy, Docker tests, JSON Schema) and cap unverified synthetic prose.
4. **Silent Benchmark Contamination (Medium Impact):** Teacher models or web crawls leaking eval items into training. *Mitigation:* Air-gapped protected test vault + automated 13-gram & embedding decontamination.

## 3. Repository Discovery & Reference Architecture Ledger (Part 21)

*Note: All repositories below are studied strictly to understand published algorithms and engineering patterns under their respective open-source licenses—never for proprietary copying or license violation.*

| Project | Canonical URL | License | Language | Core Value & Integration Recommendation |
|---|---|---|---|---|
| **NanoGPT / modded-nanogpt** | `https://github.com/KellerJordan/modded-nanogpt` | MIT | Python | Reference Muon optimizer + speedrun tricks; **study & adapt Muon/WSD patterns**. |
| **Moonlight (Muon Scaling)** | `https://github.com/MoonshotAI/Moonlight` | MIT | Python | Distributed Muon + weight decay + update RMS scaling; **adopt scaling math**. |
| **MaxText** | `https://github.com/AI-Hypercomputer/maxtext` | Apache-2.0 | Python/JAX | Gold-standard TPU v5e-8 FSDP/SPMD Transformer pretraining; **primary reference for TPU pipeline**. |
| **TorchTitan** | `https://github.com/pytorch/torchtitan` | BSD-3 | Python | Native PyTorch FSDP2 + Llama-style training; **reference for GPU pipeline**. |
| **Hugging Face `datatrove`** | `https://github.com/huggingface/datatrove` | Apache-2.0 | Python/Rust | FineWeb-Edu filtering & MinHash dedup algorithms; **reference for `omega-data` rules**. |
| **Hugging Face `tokenizers`** | `https://github.com/huggingface/tokenizers` | Apache-2.0 | Rust/Python | Production Byte-Level BPE; **integrate directly as dependency**. |
| **Hugging Face `candle`** | `https://github.com/huggingface/candle` | MIT/Apache-2.0 | Rust | Minimalist Rust tensor/LLM inference; **integrate for reference parity**. |
| **`mistral.rs`** | `https://github.com/EricLBuehler/mistral.rs` | MIT | Rust | High-performance Rust LLM serving + ISQ + PagedAttention; **primary Rust serving engine**. |
| **`burn` & `cubecl`** | `https://github.com/tracel-ai/burn` | MIT/Apache-2.0 | Rust | Next-gen pure-Rust DL & portable GPU kernel compiler; **monitor for v2 custom kernels**. |
| **`polars` & `datafusion`** | `https://github.com/pola-rs/polars` | MIT/Apache-2.0 | Rust | Out-of-core columnar data processing; **integrate directly into `omega-data`**. |
| **`rust-mcp-sdk`** | `https://github.com/rust-mcp-stack/rust-mcp-sdk` | MIT | Rust | Stateless MCP 2026-07-28 server/client SDK; **integrate for typed agent tools**. |
| **`lm-evaluation-harness`** | `https://github.com/EleutherAI/lm-evaluation-harness` | MIT | Python | Standardized benchmark evaluation; **integrate directly into eval pipeline**. |
| **`inspect_ai`** | `https://github.com/UKGovernmentBEIS/inspect_ai` | MIT | Python | Sandboxed agentic & safety evaluation framework; **integrate for red-teaming & tool evals**. |
| **`trl`** | `https://github.com/huggingface/trl` | Apache-2.0 | Python | SFT, DPO, ORPO, GRPO trainers; **integrate directly for post-training**. |
