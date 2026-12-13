# 14 — Independent Evaluation & Red-Teaming Framework

---

## 1. Evaluation Infrastructure Stack
- **Primary Core Harness:** **EleutherAI `lm-evaluation-harness`** (MIT) — standardized, reproducible zero/few-shot evaluation across 60+ benchmarks with Hugging Face, vLLM, and local backends.
- **Agentic & Tool-Use Harness:** **UK AISI `Inspect AI`** (MIT) — purpose-built for multi-turn agent evals, sandboxed code execution, and custom safety/red-team graders.
- **Metric Utilities:** **Hugging Face `evaluate`** + custom Rust latency/throughput profiler (`omega-bench`).

## 2. Benchmark Matrix Across Capabilities

| Capability Domain | Public Benchmarks | Primary Metric | Target Stage |
|---|---|---|---|
| **Base Language Modeling** | Held-out FineWeb-Edu, Wikipedia-HI, Code, Math perplexity | Bits-per-byte (BPB) / Perplexity | All (`Tiny` → `3B`) |
| **General Knowledge & Reasoning** | MMLU, MMLU-Pro, ARC-Challenge, HellaSwag, BBH | Accuracy (0-shot / 5-shot) | `350M` → `3B` |
| **Mathematics** | GSM8K, MATH-500, GSM8K-Hi | Exact Match (SymPy-normalized) | `350M` → `3B` |
| **Programming** | HumanEval+, MBPP+, Rust-Eval subset | `pass@1`, `pass@10` (sandboxed) | `350M` → `3B` |
| **Instruction Following** | IFEval, **IFEval-Hi** (BHASHA 2025) | Prompt-level & Instruction-level Strict Accuracy | `100M` → `3B` |
| **Hindi & Indic Multilingual** | **MILU**, **IndicMMLU-Pro**, **MT-Bench-Hi**, **ChatRAG-Hi**, **BFCL-Hi** + custom Hinglish suite | Accuracy / Win-rate / Schema Pass | `100M` → `3B` |
| **Long Context** | Needle-in-a-Haystack (NIAH), RULER (2K → 32K) | Retrieval Accuracy | `350M` → `3B` |
| **Tool Use & Structured Output** | BFCL (Berkeley Function Calling Leaderboard), JSON Schema Stress Test | AST Match & Execution Pass | `350M` → `3B` |
| **Safety & Hallucination** | TruthfulQA, SimpleQA-subset, Prompt-Injection & Jailbreak Red-Team Suite | Refusal Accuracy, Hallucination Rate | `350M` → `3B` |
| **Systems Efficiency** | `omega-bench` (CPU, T4, Consumer GPU) | TTFT (ms), Decode tok/s, Peak RAM/VRAM | All |

## 3. Four-Tier Metric Isolation
1. **Training Metrics:** Step loss, grad norm, LR, MFU (logged continuously to MLflow).
2. **Development Metrics:** Fast 10-minute proxy suite (held-out BPB + 200-item GSM8K/HumanEval/IFEval-Hi mini-split) used during hyperparameter tuning.
3. **Validation Metrics:** Full open validation suite used for checkpoint selection.
4. **Protected Final Test Metrics:** Strictly quarantined private/held-out split evaluated **only once per release candidate** to prevent implicit overfitting.
