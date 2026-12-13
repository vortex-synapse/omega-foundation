# 13 — Self-Improving Evolution Engine (Anti-Contamination & Rollback Design)

The Evolution Engine turns OMEGA from a static checkpoint into a disciplined, self-correcting laboratory flywheel—**without** ever allowing benchmark leakage, hallucination loops, or unapproved self-promotion.

---

## 1. Closed-Loop 14-Stage Architecture

1. **Model Execution:** Run current stable checkpoint (`omega-prod`) on internal development tasks, red-team suites, and user-approved logs.
2. **Independent Evaluation:** Score outputs via isolated deterministic verifiers and protected eval harness.
3. **Failure Collection:** Capture inputs, model outputs, tool traces, and verifier errors into `evolution/failures_raw/`.
4. **Failure Classification:** Tag each failure into one of 11 canonical buckets: *Knowledge Gap, Reasoning Failure, Mathematical Error, Coding Error, Instruction Failure, Hallucination, Language Weakness (Hindi/Hinglish), Context Failure, Tool-Use Failure, Safety Failure, Performance Regression*.
5. **Root-Cause Analysis:** Cluster failures to separate *data deficit* vs. *tokenizer/formatting issue* vs. *capacity ceiling*.
6. **Targeted Research:** Retrieve relevant open papers, documentation, or clean public seed corpora addressing the failure cluster.
7. **Teacher Assistance:** Route failure *archetypes* (never raw protected test prompts!) to permitted Apache-2.0/MIT teachers (`Qwen3`, `DeepSeek-R1/V3`, `Nemotron-3`, `gpt-oss`).
8. **Synthetic Data Generation:** Generate diverse, mutated training examples + negative/rejected pairs targeting the root cause.
9. **Executable Data Verification:** Pass 100% of synthetic samples through Python/SymPy, Docker unit tests, JSON Schema, or retrieval-entailment verifiers; reject anything uncertain.
10. **Decontamination Gate:** Reject any generated sample with 13-gram overlap or embedding cosine similarity >0.85 against any protected benchmark.
11. **Candidate Training:** Run targeted SFT, DPO/ORPO, or GRPO update on a branched candidate checkpoint (`omega-cand-<id>`).
12. **Regression Testing:** Evaluate candidate on full protected test suite (all 11 domains) + latency/memory checks.
13. **Baseline Comparison Report:** Auto-generate statistical diff table (bootstrap confidence intervals) comparing `omega-cand` vs `omega-prod`.
14. **Human Approval & Promotion:** Human owner reviews diff report and signs release tag. Previous stable checkpoint remains archived for instant one-command rollback.

## 2. Hard Anti-Gaming Invariants
- **Immutable Test Vault:** Protected final test sets live in a separate private repo/encrypted archive inaccessible to the synthetic data generator or candidate training scripts.
- **No Self-Approval:** The candidate model and coding agents **cannot** modify benchmark definitions, edit scoring scripts, or merge release tags.
- **Memorization Check:** Every cycle includes **freshly synthesized isomorphic test variants** (changed variable names, numbers, and Hindi/English phrasing) to verify genuine generalization rather than rote memorization.

## 3. OMEGA INTELLIGENCE: Anti-Hallucination, 7-Category Memory & 4 Learning Pathways
- **Anti-Hallucination States:** Every factual claim passes retrieval + deterministic solver/entailment verification and emits **`VERIFIED`**, **`UNCERTAIN`**, or **`UNSUPPORTED`** (abstain/clarify). Never equate token probability with truth.
- **7-Category Persistent Memory (Oracle Cloud):** Working (Redis), Episodic, Semantic (`pgvector`), Procedural, Project, Temporal, and Relational (Knowledge Graph) — strictly separating user-stated facts from verified external facts.
- **4 Self-Improvement Pathways:** (1) Memory improvement, (2) Skill/tool improvement, (3) Weight retraining, (4) Architecture improvement — all isolated, benchmark-gated, and human-approved under **OMEGA GUARD**.
