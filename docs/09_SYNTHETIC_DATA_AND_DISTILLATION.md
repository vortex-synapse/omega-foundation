# 09 — Synthetic Data Generation, Verification & Distillation

---

## 1. Distillation Modalities & Selection

| Method | Mechanism | Compute Cost | Tokenizer Coupling | Verdict for OMEGA |
|---|---|---|---|---|
| **Sequence-Level (Response) Distillation** | Train student via CE loss on verified teacher outputs. | **Low** (offline generation + standard SFT/CPT) | **None** (any teacher → `omega-tok`) | **PRIMARY METHOD (v1)** |
| **Rejection Sampling / Best-of-N** | Generate $K=4..8$ teacher candidates per prompt; keep only verifier-passing traces. | Medium | None | **PRIMARY FOR MATH, CODE & TOOLS** |
| **On-Policy / Multi-Teacher Logit Distillation** | Match student logits to teacher top-$k$ KL divergence. | High (teacher forward pass online or huge logit cache) | **Requires identical tokenizer** (incompatible across Qwen/DeepSeek → `omega-tok`) | **DEFER (v2)** — Use only for OMEGA-1B → OMEGA-100M/350M self-distillation where tokenizer matches! |
| **Feature-Based Distillation** | Align intermediate hidden states. | High | Requires aligned layer/dim projections | **REJECT** (poor ROI vs verified sequence distillation + GRPO) |

## 2. Synthetic Data Generation Recipes
- **Seed-Driven Evol-Instruct:** Start from legally clean public seeds (Wikipedia-HI, FineMath, permissive GitHub issues, synthetic API specs) and evolve complexity along depth (multi-step reasoning, edge cases) and breadth (Hindi/Hinglish code-switching, JSON schemas).
- **Curriculum Stratification:** Tag every synthetic sample with difficulty tier (`L1_basic` → `L4_hard`) and feed in progressive stages so 350M/1B students do not collapse on ultra-long CoT traces too early.
- **Preference Pairs (DPO / ORPO):** Automatically construct `(chosen, rejected)` pairs using **verifier-passing vs. verifier-failing** generations from the student itself (on-policy) + teacher corrections.

## 3. Mandatory Verification Architecture (Zero Unverified Ingestion)

Every synthetic sample MUST pass its domain verifier before entering `datasets/synthetic_verified/`:

| Domain | Verification Pipeline | Rejection Criterion |
|---|---|---|
| **Mathematics** | Extract final expression + intermediate steps → execute in isolated **Python + SymPy** sandbox → cross-check against ground truth or independent second teacher. | Execution error, symbolic mismatch, or teacher disagreement → **REJECT**. |
| **Coding (Python/Rust)** | Run generated code + teacher/benchmark unit tests inside **ephemeral network-isolated Docker/nsjail container** + `ruff`/`clippy` static analysis + `bandit` security scan. | Any test failure, timeout (>5s), syntax/borrow error, or unsafe pattern → **REJECT**. |
| **Tool Use & Structured Output** | Validate against strict **JSON Schema** (`jsonschema` / Rust `serde`) + execute mock deterministic tool call and verify argument types. | Schema violation or hallucinated tool/parameter name → **REJECT**. |
| **Factual / Research** | Ground generation strictly in retrieved source chunks (FineWiki / open docs); run NLI/entailment check verifying every claim is supported by context + date check. | Unsupported entity, outdated date, or contradiction → **REJECT**. |
| **Hindi / Hinglish & Language** | Script-consistency check, perplexity outlier filter, grammar/fluency check, plus **2% human-reviewed audit sample** per batch. | Garbled Devanagari, English-only fallback when Hindi requested, or repetitive loops → **REJECT**. |

## 4. Provenance & Confidence Schema
Every verified record stores: `sample_id`, `seed_source_id`, `teacher_id`, `teacher_license`, `verifier_name`, `verifier_version`, `verification_status ("PASS")`, `confidence_score`, `decontamination_checked (bool)`, and `created_at`.
