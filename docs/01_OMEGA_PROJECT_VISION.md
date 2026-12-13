# 01 — OMEGA FOUNDATION: Project Vision, Lineage Policy & Engineering Charter

**Project Classification:** Independent Foundation Model Research & Development  
**Status:** Architecture Discovery & Validation (December 2026)  
**Research Standard:** Reproducible Independent AI Research Laboratory  
**Systems Language:** Rust | **Training Language:** Python (PyTorch / JAX) | **Compute:** Kaggle GPU (T4 x2) + Validated TPU (v5e-8)

---

## 1. Mission & Non-Negotiable Engineering Identity

OMEGA FOUNDATION is an independently engineered foundation-model family and research stack. It is designed from first principles to own the entire vertical lifecycle—from raw corpus provenance and tokenizer training to random-initialization pretraining, verified synthetic distillation, independent evaluation, and Rust-native inference serving.

### What OMEGA Is NOT
To enforce laboratory rigor and prevent scope drift, OMEGA explicitly rejects the following anti-patterns:
- **Not a wrapper** around Qwen, DeepSeek, Llama, or commercial APIs.
- **Not an API aggregator** or multi-model router marketed as an original model.
- **Not a RAG chatbot** or collection of disconnected prompt-engineering scripts.
- **Not a renamed fine-tune** of an existing open-weight checkpoint misrepresented as pretrained from scratch.

## 2. Ten Owned Core Subsystems

OMEGA maintains full version-controlled ownership over:
1. **Model Architecture & Configs** — Deterministic `omega-core` specification (JSON/YAML schemas + PyTorch/JAX/Rust reference implementations).
2. **Tokenizer & Vocabulary** — Independently trained Byte-Level BPE (`omega-tok`, 49,152 vocab) balanced for English, Hindi (Devanagari), Hinglish (Romanized Hindi), and source code.
3. **Initialization & Training Code** — Reproducible training harness with deterministic seeding, exact parameter verification, and loss-spike recovery.
4. **Training Datasets & Provenance Ledger** — Cryptographically hashed manifests recording URL, owner, license, collection date, and commercial status for every shard.
5. **Model Checkpoints & Weights** — SafeTensors and GGUF artifacts with SHA-256 checksums, optimizer state snapshots, and rollback guarantees.
6. **Pretraining & Post-Training Pipelines** — Distinct, modular pipelines for Pretraining, Continued Pretraining (CPT), SFT, Distillation, DPO/ORPO, and GRPO.
7. **Evaluation & Red-Teaming Suite** — Isolated, leak-protected benchmark harness covering general knowledge, math, code, instruction following, Indic/Hindi, and safety.
8. **Inference Runtime & API** — Rust-first serving stack (`mistral.rs` / `candle` + `axum` / `tokio`) benchmarked against `llama.cpp` and `vLLM`.
9. **Model Versioning & Release Governance** — Semantic versioning (`omega-<size>-<lineage>-v<major>.<minor>.<patch>`), model cards, and mandatory human approval gates.
10. **Self-Improving Evolution Engine** — Closed-loop failure mining, verified synthetic data generation, regression gating, and safe promotion.

## 3. Strict Model Lineage Taxonomy

OMEGA never obscures or misrepresents model provenance. Every released checkpoint MUST carry one of five immutable lineage tags in its manifest and model card:

| Lineage Tag | Definition | Allowed Weight Origin | Example Naming |
|---|---|---|---|
| `scratch` | Original model trained from random initialization on OMEGA-owned token streams. | Random init (`Kaiming`/`Normal`) | `omega-350m-scratch-v0.1` |
| `cpt` | Continued-pretrained checkpoint extending an OMEGA `scratch` or legally compatible open base. | Explicitly cited base SHA | `omega-350m-cpt-code-v0.2` |
| `sft` | Supervised fine-tuned checkpoint trained on instruction/chat/tool datasets. | Explicitly cited base/CPT SHA | `omega-350m-sft-v0.2` |
| `distilled` | Student model trained via sequence-level or logit-level distillation from permitted teachers. | Random init or OMEGA base + teacher manifest | `omega-350m-distilled-v0.3` |
| `teacher-derived` | Any checkpoint fine-tuned from a third-party open-weight base (used only as an external benchmark or short-term utility baseline, never branded as OMEGA-original). | Third-party Apache-2.0/MIT base | `baseline-qwen3-0.6b-ft` |

## 4. Brutal Honesty Principle

As a laboratory charter, every engineering decision is stress-tested against physics, FLOPs, VRAM, and license law before writing production code. Free Kaggle resources cannot train a frontier 70B+ model from scratch, and pretending otherwise wastes months. Instead, OMEGA targets **high-efficiency Small Language Models (SLMs: 31M → 100M → 350M → 1B)** where disciplined architecture, clean data curation, Muon optimization, and verifiable synthetic distillation produce genuinely useful, fast, domain-capable models—while building the exact software architecture that scales seamlessly when paid compute becomes available.

## 5. Expanded Three-Product Ecosystem (Hybrid Master Plan v2.0)

1. **OMEGA FOUNDATION:** Independent neural model family (`OMEGA-10M` → `100M` → `350M` → `1B` → `3B` → `7B` → `OMEGA-MoE` → `OMEGA-MM` multimodal).
2. **OMEGA INTELLIGENCE:** Cognitive & knowledge system — Anti-Hallucination Engine (`VERIFIED` / `UNCERTAIN` / `UNSUPPORTED`), 7-category persistent Memory Engine (PostgreSQL + `pgvector` + Redis + Knowledge Graph), and Reasoning Engine.
3. **OMEGA JARVIS:** 10-agent autonomous personal & engineering assistant (Research, Coding, Scientific, Memory, Vision, Voice, Automation, Verification, Planning, Security) governed by **OMEGA GUARD** with mandatory human approvals.

### Strict Phased Execution Rule
Complete **Phase 0 (Infra & Benchmarks) → Phase 1 (`OMEGA-10M`, 32K vs 48K ablation, AdamW baseline, checkpoint recovery) → Phase 2 (`OMEGA-100M`, Muon + WSD upgrade, baseline eval)** before building JARVIS, MoE, or Multimodal subsystems.
