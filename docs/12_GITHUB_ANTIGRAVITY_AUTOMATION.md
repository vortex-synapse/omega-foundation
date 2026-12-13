# 12 — GitHub Monorepo, Antigravity & Codex Automation Architecture

**Source of Truth:** GitHub is the single authoritative ledger for all code, model configs, dataset manifests, evaluation reports, and release tags.

---

## 1. Monorepo Architecture

```text
omega-foundation/
├── Cargo.toml                 # Rust workspace (data, tokenizer, serve, orchestrator)
├── pyproject.toml             # Python training, post-training & eval package
├── configs/
│   ├── models/                # omega-10m.json, omega-100m-*.json, omega-350m.json, omega-1b.json, omega-3b.json
│   ├── training/              # tpu_pretrain.yaml, t4_sft.yaml, grpo.yaml
│   └── eval/                  # benchmark_suites.yaml
├── crates/
│   ├── omega-data/            # Rust Polars/Arrow/MinHash/PII data factory
│   ├── omega-tok/             # Tokenizer training & fertility profiler
│   ├── omega-serve/           # Axum + mistral.rs / candle inference API
│   └── omega-orchestrator/    # Kaggle/rclone sync, quota monitor, MCP server
├── python/
│   └── omega_train/           # PyTorch (T4) & JAX (TPU) trainers, Muon, TRL, eval
├── scripts/                   # verify_model_specs.py, bench_accelerator.py, rclone_sync.sh
├── docs/                      # 01_OMEGA_PROJECT_VISION.md ... 20_UNRESOLVED_QUESTIONS_AND_RISKS.md
├── manifests/                 # Immutable dataset & checkpoint SHA-256 ledgers
└── .github/workflows/         # CI: cargo test/clippy, pytest, spec verifier, gitleaks
```

## 2. Antigravity & Codex Quota Reality (Verified Dec 2026)
- **Antigravity is NOT unlimited.** As of May–Dec 2026:
  - **Individual Free ($0/mo):** Unlimited tab completions, **basic weekly agent quota** (resets weekly; no rollover).
  - **Google AI Pro ($19.99/mo):** Shared token pool across Gemini Flash/Pro refreshed every 5 hours up to a weekly cap.
  - **Google AI Ultra 5x ($99.99/mo) / 20x ($199.99/mo):** 5x and 20x Pro allowance; non-Gemini models remain on separate fixed limits.
- **Design Implication:** Build **resumable, checkpointed agent workflows** with explicit task state files (`agent_state.json`) so hitting a 5-hour or weekly quota pauses cleanly without losing progress. Use Flash-class models for routine linting/docs/test generation and reserve Pro/Codex reasoning quota for architecture & debugging.

## 3. Governed Agent Loop & Security Boundaries

| Guardrail | Enforcement Mechanism |
|---|---|
| **Explicit Task Budget** | Max 15 tool/edit iterations, max 3 retries per failing test, hard 20-minute wall-clock timeout per task. |
| **Branch Isolation** | Agents may ONLY commit to `agent/<task-id>` branches; `main` is branch-protected requiring passing CI + human PR approval. |
| **Mandatory Test Gates** | `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test`, `pytest`, `python3 scripts/verify_model_specs.py`, and `gitleaks detect`. |
| **Checkpoint Protection** | Agents have **read-only** access to `manifests/` and **zero write/delete access** to `gdrive` checkpoints or Kaggle credentials. |
| **Zero Secret Exposure** | No API keys, Kaggle tokens, or rclone configs in workspace `.env` files readable by untrusted repo code; use OS keyring / GitHub Secrets. |
| **Audit Trail** | Every agent session appends a signed summary (prompt hash, files changed, tests run, token cost) to `logs/agent_audit.jsonl`. |
