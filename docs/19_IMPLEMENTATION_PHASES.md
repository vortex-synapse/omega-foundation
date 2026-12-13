# 19 — Phased Implementation Roadmap & Exit Gates

Every phase has hard, measurable exit gates. **Never advance to the next phase until all exit gates pass.**

---

## Phase 0 — Foundation, Repo & Hardware Verification (Weeks 1–2)
- **Deliverables:** Initialize GitHub monorepo (`Cargo.toml`, `pyproject.toml`, CI with `gitleaks` + `cargo clippy` + `pytest`); verify actual Kaggle account quotas (`T4 x2` & `TPU v5e-8` identity verification); test `rclone` sync to existing `gdrive` remote; run `scripts/bench_accelerator.py` on both T4 x2 and TPU v5e-8.
- **Exit Gate:** Verified live tokens/sec & MFU on both accelerators; deterministic checkpoint save/sync/resume verified with <$10^{-4}$ loss delta.

## Phase 1 — Rust Data Factory & `omega-tok` Tokenizer (Weeks 3–4)
- **Deliverables:** Build `crates/omega-data` (downloader, license gate, cleaner, FastText lang-ID, Blake3 exact dedup, MinHash-LSH near-dedup, PII scrubber, Parquet/manifest emitter); train `omega-tok` (49,152 vocab); shard initial 20B-token curated corpus (FineWeb-Edu + FineMath + permissive Stack v2 + Sangraha Hindi/Hinglish).
- **Exit Gate:** Fertility ≤1.30 (EN), ≤1.45 (Code), ≤1.85 (Hindi); 100% shards have verified SPDX licenses; zero 13-gram overlap with protected eval sets.

## Phase 2 — `OMEGA-10M` (8.65M) & `OMEGA-100M` (99.7M) Pipeline Proof (Weeks 5–6)
- **Deliverables:** Train `OMEGA-10M` (1B tokens, <1h T4x2 / <10m TPU) and `OMEGA-100M` (5B tokens, ~1.5h TPU v5e-8) from random initialization; benchmark Muon vs AdamW convergence; verify PyTorch ↔ JAX ↔ Candle numerical forward-pass parity.
- **Exit Gate:** Smooth loss curves with zero unrecovered spikes; Muon convergence verified; exact logit parity (<$10^{-3}$ max abs diff) between PyTorch and Rust `candle`.

## Phase 3 — `OMEGA-350M` (353.7M) First Useful Scratch SLM (Weeks 7–9)
- **Deliverables:** Pretrain `OMEGA-350M-scratch-v0.1` on 15B–20B tokens on TPU v5e-8 (1–2 weeks quota) using WSD schedule + high-density cooldown; build `omega-teacher` adapter + executable verifiers (Python/SymPy + Docker code sandbox); generate 100K–250K verified synthetic SFT/DPO pairs; run SFT + ORPO/DPO on T4 x2.
- **Exit Gate:** Beats random/baseline on GSM8K, HumanEval+, IFEval, and IFEval-Hi; exports cleanly to SafeTensors + GGUF; serves at >60 tok/s on CPU/consumer GPU via `mistral.rs` / `llama.cpp`.

## Phase 4 — `OMEGA-1B` (1.00B) Flagship SLM & Evolution Engine (Weeks 10–16)
- **Deliverables:** Pretrain `OMEGA-1B-scratch-v0.1` on 20B–50B tokens (3–4 weeks Kaggle TPU v5e-8 for Chinchilla 20B, or Scenario B spot burst for 50B); run full post-training (SFT → DPO → GRPO with verifiable math/code/tool rewards); activate v1 Self-Improving Evolution Engine with human-gated promotion; deploy `omega-serve` Rust API gateway with Prometheus/OTel metrics.
- **Exit Gate:** Positive benchmark progression over 2 full evolution cycles with zero protected-test regression; documented rollback drill passed.

## Phase 5 — Scaling Research (`OMEGA-3B`, MoE & Hybrid SSM) (Month 5+)
- **Deliverables:** Apply for TPU Research Cloud / compute grants; prototype `OMEGA-3B` dense and `OMEGA-MoE` / `OMEGA-Hybrid` (Mamba-2 + GQA) architectures using the proven OMEGA data, eval, and serving stack.
