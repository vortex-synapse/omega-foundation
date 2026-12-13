# 18 — Final Recommended OMEGA Architecture (Master Blueprint)

This document synthesizes all validated decisions into one cohesive, build-ready architecture.

---

## 1. End-to-End System Stack

```text
[Raw Open Corpora] -> [Rust Data Factory: Polars + Arrow + MinHash + PII + License Gate]
                           |
                           v (uint16 packed shards + SHA-256 Manifest)
                      [omega-tok: Rust Byte-Level BPE (49,152 vocab: EN/HI/Hinglish/Code)]
                           |
           +---------------+---------------+
           |                               |
           v                               v
[TPU v5e-8 Pretraining (JAX/Flax)]   [T4 x2 Post-Training & Eval (PyTorch/TRL)]
 - OMEGA-Dense-v1 (GQA+SwiGLU+QK-Norm) - SFT, DPO/ORPO, GRPO (Sandboxed Verifiers)
 - Muon (2D) + AdamW (1D/Embed)        - Apache-2.0/MIT Teachers (Qwen3/DeepSeek/Nemotron/gpt-oss)
 - WSD LR Schedule + Native BF16       - lm-eval + Inspect AI + IFEval-Hi + Protected Test Vault
           |                               |
           +---------------+---------------+
                           |
                           v (SafeTensors + GGUF + SHA-256 -> rclone gdrive -> GitHub Release)
                [Rust Inference & Gateway: mistral.rs / llama.cpp + Axum + Tokio + OTel]
                           |
                           v
                [Self-Improving Evolution Engine (Human-Gated Promotion + Rollback)]
```

## 2. Locked v1 Technical Decisions
1. **Model Architecture:** `OMEGA-Dense-v1` — Decoder-Only Transformer, GQA (4:1/5:1), SwiGLU, Pre-RMSNorm + QK-RMSNorm, RoPE, tied embeddings (≤1B).
2. **Initial Milestones:** `OMEGA-10M` (8.65M) → `OMEGA-100M` (99.68M) → `OMEGA-350M` (353.69M) → `OMEGA-1B` (1,002.53M).
3. **Tokenizer:** Independently trained `omega-tok` (49,152 vocab, Byte-Level BPE, `uint16` shards).
4. **Optimizer & Schedule:** **Muon + AdamW** hybrid with **WSD (Warmup–Stable–Decay)** learning rate schedule.
5. **Hardware Split:** **TPU v5e-8** for pretraining/CPT; **T4 x2** for SFT, DPO, GRPO, and evaluation.
6. **Rust Stack:** `Polars`/`Arrow`/`DataFusion` (data), `tokenizers` (vocab), `mistral.rs` + `llama.cpp` (inference), `Tokio`/`Axum`/`SQLx` (API/ledger), `rust-mcp-sdk` (MCP tools).
7. **Permitted Teachers:** `Qwen3/3.5` (Apache-2.0), `DeepSeek-R1/V3.2` (MIT), `NVIDIA Nemotron-3` (OpenMDW), `gpt-oss` (Apache-2.0), `Mistral` Apache-2.0 models. **Explicitly Excluded:** Gemma, Llama.
8. **Governance:** SafeTensors-only weight exchange, air-gapped test sets, executable verifiers, human-approved releases.
