# 17 — Cost Analysis & Multi-Stage Scaling Roadmap

Costs are presented in **INR (₹)** and **USD ($)** (reference rate ~₹85/$1; verify live cloud pricing at execution).

---

## 1. Tiered Budget Breakdown

| Tier | Monthly Budget | Compute Stack | Storage & Ops | Target OMEGA Milestones |
|---|---|---|---|---|
| **Tier 0: Free Lab** | **₹0 ($0/mo)** | Local PC + Kaggle Free (~30h/wk T4x2 + ~20h/wk TPU v5e-8) + Antigravity Free | 20 GB Kaggle + Google Drive (`gdrive`) + GitHub Free + SQLite/Local MLflow | `OMEGA-10M`, `OMEGA-100M`, `OMEGA-350M` (full scratch + SFT/DPO/GRPO), `OMEGA-1B` (Chinchilla 20B tok over 3–4 wks TPU) |
| **Tier 1: Indie Lab** | **₹8,500–₹25,500 ($100–$300/mo)** | Kaggle Free + Spot Cloud GPU bursts (e.g., 1×–4× A100/H100 on RunPod/Vast/Modal at ~$1.20–$2.20/GPU-hr) + Antigravity Pro ($19.99/mo) | Cloudflare R2 / Backblaze B2 (1–2 TB @ $5–$15/mo) | `OMEGA-1B` overtrained (50B–100B tokens, ~$150–$280 one-time run) + High-volume teacher API distillation ($20–$50) |
| **Tier 2: Pro Lab** | **₹2L–₹20L+ ($2,500–$25,000+/mo)** | Dedicated 8× H100/H200 or GCP TPU v5e/v6e Pods (or Google TPU Research Cloud grant) | GCS/S3 NVMe + Managed Postgres/Grafana/Prometheus | `OMEGA-3B` (300B–1T tokens), `OMEGA-7B` dense, `OMEGA-12B-A2B` MoE / Hybrid Mamba-Transformer |

## 2. Observability & Experiment Management Stack
- **Free/Indie Tier (Zero Overhead):** **MLflow** (local SQLite backend + synced Parquet logs in Git) + **DVC** (pointing to `gdrive` or R2) + **Optuna** (for LR/WD sweeps on `OMEGA-10M`).
- **Production/Scale Tier:** **PostgreSQL** (MLflow + provenance ledger) + **Redis** (API rate-limit & job queue) + **OpenTelemetry + Prometheus + Grafana** (live GPU/TPU utilization, token throughput, API latency).

## 3. Economic Inflection Points (When to Stop Using Free Compute)
- **Do NOT pay for cloud GPUs** until `OMEGA-10M` and `OMEGA-100M` train cleanly, resume deterministically, and pass automated evals on Kaggle.
- **Do NOT attempt >50B-token pretraining on Kaggle**—at that scale, session restart overhead and TPU queue times waste more researcher hours than a $150 spot H100 burst.
- **Apply for Grants Before Scaling to 3B+:** Google **TPU Research Cloud (TRC)**, Hugging Face community GPU grants, and academic/startup cloud credits can fund `OMEGA-1B`/`3B` overtraining without personal capital burn.
