# 02 — Master Research Questions & Evidence-Based Validation (A–L)

This document answers all 12 core research questions from Part 3 with quantitative calculations, confidence levels, hardware constraints, and explicit debunking of common assumptions.

---

### Q-A: Can an independent foundation model be built with this infrastructure?
- **Verdict:** **Yes, up to 350M–1B parameters**—provided you use **TPU v5e-8 for pretraining** and **T4 x2 strictly for post-training, evaluation, and distillation**. Attempting to pretrain a 1B model from scratch on Kaggle T4 x2 alone is mathematically infeasible (~644–1,031 GPU hours = 21–34 weeks of 30h/wk quota).
- **Confidence:** High (grounded in verified FLOPs and hardware throughput).
- **Limitation:** You will build an independent **Small Language Model (SLM)** family, not a frontier generalist competing with 70B–671B models.

### Q-B: Which architecture gives the best performance per rupee, GPU hour, memory, and training token?
- **Verdict:** A **modernized Llama/Qwen3-style Decoder-Only Transformer** featuring **Grouped Query Attention (GQA 4:1)**, **SwiGLU MLP**, **Pre-RMSNorm**, **QK-RMSNorm** (for FP16/BF16 stability), **RoPE** (base 10,000 → 1,000,000 via ABF/YaRN), and **tied embeddings** (for ≤1B models).
- **Why:** Achieves maximum Tensor Core / TPU MXU utilization (30–45% MFU), requires zero custom CUDA kernels to run fast on Turing T4 or TPU v5e, slashes KV-cache memory by 4x via GQA, and enjoys 100% ecosystem compatibility in PyTorch, JAX, Candle, mistral.rs, and llama.cpp.
- **Confidence:** High.

### Q-C: Which capabilities can realistically be acquired through synthetic-data distillation?
- **High Transfer (Realistic for 350M–1B students):** Formatting/JSON schema adherence, structured tool calling, Hindi/Hinglish conversational fluency, narrow domain Q&A, single-file Python/Rust code synthesis, step-by-step arithmetic and GSM8K-level math, and concise summarization.
- **Low/Poor Transfer (Unrealistic at ≤1B):** Broad encyclopedic long-tail world knowledge (capacity-bound by parameter count), deep multi-file software architecture, competition-level math (AIME/IMO), and ungrounded multi-hop reasoning without external tools/RAG.
- **Critical Warning:** Distilling unverified teacher Chain-of-Thought (CoT) causes **error amplification and verbose hallucination**. Only execution-verified or consensus-checked traces may enter training.
- **Confidence:** High.

### Q-D: What can be achieved through 30 GPU hours and 20 TPU hours per week?
Assuming Kaggle's current quotas (verified Nov/Dec 2026: ~30h/wk GPU T4 x2, ~20h/wk TPU v5e-8, Saturday 00:00 UTC reset):
- **20 TPU v5e-8 hours/week** (at 473–709 effective BF16 TFLOPS):
  - **OMEGA-10M (8.65M):** Full Chinchilla pretrain (0.17B tok) in **<1 minute** (and 50x overtrain 0.43B tok in ~1 minute).
  - **OMEGA-100M (99.7M):** Full Chinchilla pretrain (2.0B tok) in **~0.5–0.7 hours**; 50x overtrain (5.0B tok) in **~1.2–1.8 hours**.
  - **OMEGA-350M (353.7M):** Full Chinchilla pretrain (7.1B tok) in **~5.9–8.8 hours**; 50x overtrain (17.7B tok) in **~14.7–22.1 hours** (1 week of TPU quota!).
  - **OMEGA-1B (1.00B):** Full Chinchilla pretrain (20.1B tok) in **~47.2–70.9 hours** (3–4 weeks of continuous TPU quota).
- **30 GPU T4 x2 hours/week** (at 32.5–52.0 effective FP16 TFLOPS):
  - Best spent on **SFT (1–3h per run)**, **DPO/ORPO (2–4h)**, **GRPO with Python/Rust sandbox verifiers (4–8h)**, **lm-eval / IFEval / HumanEval benchmarks (2–4h)**, and **local 7B–14B quantized teacher inference** for synthetic data generation.
- **Confidence:** High (subject to Kaggle TPU queue availability).

### Q-E: Which work should run on T4 GPUs vs. TPU?
- **TPU v5e-8 (128 GiB HBM, native BF16, 1,576 peak TFLOPS):** Pretraining, Continued Pretraining (CPT), large-batch sequence-level distillation, and tokenizer/data-mix ablation sweeps.
- **T4 x2 (2 × 16 GB GDDR6, FP16 only, CUDA ecosystem):** SFT/LoRA/QLoRA, DPO/ORPO, GRPO (where Python/Rust tool execution interacts dynamically with PyTorch), `bitsandbytes` 8-bit/4-bit workflows, `lm-evaluation-harness`, and Rust/CUDA inference benchmarking (`mistral.rs`, `candle`, `llama.cpp`).
- **Confidence:** High.

### Q-F: Can Rust provide meaningful speed improvements in data processing, scheduling, inference, and model execution?
- **Data Processing (HUGE WIN — 5x to 25x faster than pure Python):** Polars, Apache Arrow, DataFusion, exact/MinHash-LSH deduplication, PII regex/Aho-Corasick filtering, Unicode normalization, and `tokenizers` (already Rust under the hood) saturate all CPU cores with zero GIL contention and 3x–5x lower RAM.
- **Inference & Serving (STRONG WIN — 2x to 10x lower API overhead, single binary):** `mistral.rs`, `candle`, and `llama-cpp-rs` + `axum`/`tokio` deliver deterministic low-latency streaming APIs without Python memory bloat.
- **Orchestration & Scheduling (STRONG WIN):** Reliable state-machine daemon for Kaggle/Drive checkpoint sync, retry budgets, and MCP tool servers (`rust-mcp-sdk` / `rmcp`).
- **Pretraining Execution (DO NOT USE RUST YET):** Burn/Candle/CubeCL lack mature distributed FSDP2, FlashAttention-2/3, TPU XLA/Pallas, and Muon/DeepSpeed parity. Training in Rust today would cost 3x–6x more engineering time for slower throughput.
- **Confidence:** High.

### Q-G: Which tasks must remain in Python/PyTorch (or JAX)?
- Pretraining loops (JAX/MaxText or PyTorch/XLA on TPU; PyTorch FSDP2/DDP on GPU).
- Post-training (TRL for SFT, DPO, ORPO, GRPO; PEFT for LoRA/QLoRA).
- Distributed optimizers (Muon, 8-bit AdamW) and mixed-precision GradScaler.
- Evaluation harnesses (`lm-evaluation-harness`, `Inspect AI`, `BigCode-Eval`).
- Rapid research prototyping and notebook diagnostics on Kaggle.
- **Confidence:** High.

### Q-H: Can a small model trained from scratch learn useful language-model behaviour with the available compute?
- **Verdict:** **Yes, with disciplined data quality.** Research (TinyStories, SmolLM/SmolLM2, Qwen2.5/3-0.5B–0.6B, MobileLLM) proves that a 100M–350M model trained on 5B–20B high-density educational tokens (FineWeb-Edu + FineMath + clean Python/Rust + Indic/Hindi) learns coherent grammar, instruction following, basic coding, and structured JSON/tool output.
- **Limitation:** At 10M–100M, models are primarily **pipeline validators and narrow-task specialists** (classification, formatting, tiny code completion). Useful general conversational + reasoning behavior begins around **350M (overtrained to 15B–25B tokens)** and becomes solid at **1B (overtrained to 50B+ tokens)**.
- **Confidence:** High.

### Q-I: What model sizes and training-token budgets are realistic at each stage?
- **Stage 0 (Smoke Test):** `OMEGA-10M` (8.65M) — 0.17B–1.0B tokens (<0.5h on T4x2 or <5m on TPU).
- **Stage 1 (Pipeline Proof):** `OMEGA-100M` (99.68M) — 2.0B–5.0B tokens (~1–2h on TPU v5e-8).
- **Stage 2 (First Useful Scratch SLM):** `OMEGA-350M` (353.69M) — 7.1B (Chinchilla) to 17.7B tokens (50N overtrain) (~6–22h on TPU v5e-8).
- **Stage 3 (Flagship Free-Tier SLM):** `OMEGA-1B` (1,002.53M) — 20.1B (Chinchilla, ~47–71h TPU = 3–4 weeks) to 50B tokens (~118–177h TPU = 6–9 weeks, or ~$150–$300 rented H100/TPU).
- **Stage 4 (Paid-Compute Tier):** `OMEGA-3B` (3,009.60M) — 60B–150B tokens (requires rented cloud GPUs/TPUs; uneconomic on free Kaggle).
- **Confidence:** High.

### Q-J: How can a model improve from its own failures without contaminating benchmarks or learning incorrect teacher outputs?
1. **Air-Gapped Protected Test Sets:** Holdout evaluation benchmarks live in a separate encrypted/private repository branch with SHA-256 hashes; the evolution engine can only see aggregate pass/fail metrics, never raw test prompts during data generation.
2. **N-gram & Embedding Decontamination:** Every generated synthetic example is checked via 13-gram overlap and cosine similarity (>0.85) against all protected eval sets before entering training.
3. **Executable Verification Over LLM-as-Judge:** Math solutions must pass SymPy/Python execution; code must pass isolated unit tests in a sandboxed container; factual answers must cite retrieved evidence. Unverified or conflicting teacher outputs are **quarantined and rejected**.
4. **Regression Gating + Human Promotion:** A candidate model can only replace production if it improves target failure buckets without regressing >0.5% on any core capability benchmark, followed by explicit human sign-off.
- **Confidence:** High.

### Q-K: What is the best long-term architecture for a model family with specialist models, larger dense models, and potentially MoE?
- **Unified Spine:** Keep the exact same tokenizer (`omega-tok`), RoPE/QK-Norm/GQA/SwiGLU block, and SafeTensors naming convention across all sizes.
- **Near-Term (≤3B):** Dense models (`350M`, `1B`, `3B`) + domain-adapted CPT/LoRA specialists (Code, Hindi/Hinglish, Tool/Agent). Dense models are vastly simpler to serve and train below 3B.
- **Long-Term (≥7B total):** Transition to **Fine-Grained MoE with Shared Experts + Auxiliary-Loss-Free Load Balancing** (DeepSeek-V3 / Qwen3-MoE pattern, e.g., `OMEGA-12B-A2B`) and/or **Hybrid Mamba-2 + Attention** (Nemotron-3 pattern) once memory bandwidth and long-context (>32K) become the primary bottleneck.
- **Confidence:** High.

### Q-L: How can the entire project remain reproducible, secure, and affordable?
- **Reproducibility:** Git commit hash + deterministic data shard manifest + exact `pyproject.toml`/`Cargo.lock` + MLflow/SQLite experiment ledger tied to every checkpoint.
- **Security:** Sandboxed Docker/Firecracker execution for untrusted code/repos; secret scanning (`gitleaks`) in GitHub CI; zero credentials in notebooks or repos; human-in-the-loop approval for all model releases and agent PRs.
- **Affordability:** Zero-cost local Rust data factory + Kaggle free weekly quotas (TPU v5e-8 + T4 x2) + Google Drive (`rclone` remote `gdrive`) for checkpoint archiving + strict token/quota budgets before any paid cloud burst.
- **Confidence:** High.
