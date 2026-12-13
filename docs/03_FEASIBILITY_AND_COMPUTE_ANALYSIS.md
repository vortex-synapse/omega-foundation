# 03 — Complete Project Feasibility, Verified Compute & Real Hardware Analysis

All parameter counts, memory footprints, FLOPs, and training durations below are verified programmatically by `scripts/verify_model_specs.py` directly against `configs/models/*.json`.

---

## 1. Unified Verified Model Family Specifications (`OMEGA-10M` → `OMEGA-3B`)

Assumptions: Mixed precision (FP32 master + FP16/BF16 weights & grads + FP32 AdamW states = 16 B/param static), activation checkpointing enabled, $C \approx 6ND$.  
- **Kaggle GPU T4 x2:** 2 × 65 TFLOPS FP16 = 130 TFLOPS peak (25% conservative = 32.5 TFLOPS; 40% best-case = 52.0 TFLOPS).  
- **Kaggle TPU v5e-8:** 8 × 197 TFLOPS BF16 = 1,576 TFLOPS peak (30% conservative = 472.8 TFLOPS; 45% best-case = 709.2 TFLOPS).

| Milestone | Verified Params | Non-Embed Params | Vocab (Emb %) | VRAM DDP / FSDP-2 | Ckpt (Weights / Full) | Chinchilla (20N) | T4 x2 (20N) | TPU v5e-8 (20N) | TPU v5e-8 (50N Overtrain) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **OMEGA-10M** | 8.65M | 2.36M | 32,768 (72.7%) | 2.04 / 1.98 GiB | 0.017 / 0.104 GB | 0.17B tok | 0.05–0.08 h (3–5m) | <0.01 h | 0.01 h |
| **OMEGA-100M-32K** | 96.20M | 75.23M | 32,768 (21.8%) | 3.72 / 3.20 GiB | 0.192 / 1.154 GB | 1.92B tok | 5.93–9.49 h | 0.43–0.65 h | 1.09–1.63 h |
| **OMEGA-100M-48K** | 99.68M | 68.22M | 49,152 (31.6%) | 4.26 / 3.72 GiB | 0.199 / 1.196 GB | 1.99B tok | 6.37–10.19 h | 0.47–0.70 h | 1.17–1.75 h |
| **OMEGA-350M** | 353.69M | 303.36M | 49,152 (14.2%) | 8.80 / 6.37 GiB | 0.707 / 4.244 GB | 7.07B tok | 80.19–128.30 h | 5.88–8.82 h | 14.70–22.05 h |
| **OMEGA-1B** | 1,002.53M | 901.86M | 49,152 (10.0%) | 17.51 (OOM) / 10.24 GiB | 2.005 / 12.030 GB | 20.05B tok | 644.27–1,030.83 h | 47.24–70.86 h | 118.10–177.15 h |
| **OMEGA-3B** | 3,009.60M | 2,841.83M | 65,536 (5.6%) | 45.82 (OOM) / 24.76 GiB (OOM) | 6.019 / 36.115 GB | 60.19B tok | 5,806–9,290 h (Impossible) | 425.7–638.6 h | 1,064–1,596 h |

## 2. Actual Initial Hardware Allocation & Constraints

- **HP Pavilion Pentium N3540 (2014 Bay Trail-M, max 8 GB DDR3L, NO AVX/AVX2/FMA3):** Strictly a thin VS Code Remote-SSH client & lightweight editor. Never compile large Rust workspaces (`polars`/`candle`/`axum`) or run AVX2-dependent PyTorch CPU builds locally.
- **Oracle Cloud (Control Plane):** 24/7 Rust compiler/CI host, PostgreSQL + `pgvector` + Redis memory store, **OMEGA GUARD**, and **OMEGA JARVIS** orchestrator behind **Cloudflare Tunnel**.
- **Redmi 12 5G:** Mobile voice/JARVIS UI client & quantized GGUF edge testing.
- **Kaggle Free Tier:** **TPU v5e-8** (~20h/wk, 9h/session, native BF16) for pretraining/CPT; **GPU T4 x2** (~30h/wk, 12h/session, FP16, isolated 2×16 GB GDDR6) for SFT, DPO/GRPO, evaluation, and quantized teacher runs.
- **Google Drive 2 TB (`gdrive` rclone remote):** Permanently solves dataset & checkpoint archiving (never mount as active training disk; train on Kaggle `/kaggle/working` 20 GB SSD and sync asynchronously via `rclone copy`).

## 3. Three Laboratory Feasibility Scenarios

| Scenario | Monthly Budget | Hardware & Storage | Realistic Model Milestones | Hard Bottlenecks |
|---|---|---|---|---|
| **A. Free Lab** | **₹0 ($0/mo)** | N3540 (SSH) + Oracle Cloud Free + Cloudflare + Kaggle T4x2/TPU v5e-8 + 2 TB `gdrive` | `OMEGA-10M`, `OMEGA-100M` (full scratch+SFT), `OMEGA-350M` (18B tok in 1–2 wks TPU), `OMEGA-1B` (20B tok in 3–4 wks TPU) | TPU queue wait times, 9h/12h session limits, 20 GB local working disk |
| **B. Indie Lab** | **₹8,500–₹25,500 ($100–$300/mo)** | Free Lab + Spot Cloud GPU bursts (A100/H100) + Antigravity Pro ($19.99) | `OMEGA-1B` overtrained (50B–100B tok, ~$150–$280 one-time) + high-volume teacher API synthesis | Spot preemption; requires automated resume |
| **C. Pro Lab** | **₹2L–₹20L+ ($2.5K–$25K+/mo)** | 8× H100/H200 or GCP TPU v5e/v6e Pods (or TRC Grant) | `OMEGA-3B` (300B–1T tok), `OMEGA-7B`, `OMEGA-MoE`, `OMEGA-MM` | Capital cost & distributed engineering ops |
