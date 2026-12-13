# 16 — Security, Supply-Chain Integrity & Release Governance

---

## 1. Threat Model & Concrete Mitigations

| Risk Vector | Specific Threat to OMEGA | Mandatory Control |
|---|---|---|
| **Dataset & Model Licensing** | Accidental ingestion of Gemma/Llama outputs or GPL code contaminating commercial rights. | Automated SPDX license gate in `omega-data`; reject unattributed or non-permissive sources at ingestion. |
| **Supply-Chain / Dependency Vulns** | Compromised PyPI/crates.io package stealing Kaggle/Drive tokens or poisoning weights. | Pin exact hashes (`Cargo.lock`, `uv.lock`); run `cargo audit`, `cargo deny`, and `pip-audit` in CI on every PR. |
| **Untrusted Repo Execution** | Reverse-engineering or evaluating external codebases executes malicious `setup.py`/build scripts. | Execute untrusted repos **exclusively inside rootless, network-disabled Docker/Podman containers** with read-only mounts. |
| **Training-Data Poisoning** | Backdoor triggers or adversarial sequences injected via scraped web text or synthetic loops. | Strict domain whitelisting (FineWeb-Edu/Dolma/verified synthetic), perplexity/anomaly filtering, and canary red-team probes. |
| **Prompt Injection & Tool Hijacking** | Malicious inputs tricking agent/MCP tools into executing shell commands or exfiltrating secrets. | Strict schema-typed MCP tools (`rust-mcp-sdk`), allowlisted commands only, zero shell-eval in production APIs. |
| **Credential Leakage** | Committing `kaggle.json`, `rclone.conf`, or API keys to GitHub. | `gitleaks` pre-commit hook + GitHub Secret Scanning; store secrets solely in OS keyring / Kaggle Secrets / GitHub Secrets. |
| **Checkpoint Tampering** | Corrupted or altered weights during cloud transfer. | Mandatory **SafeTensors** (never `pickle`/`.pt` for shared weights—eliminates arbitrary code execution on load!) + SHA-256 manifests. |

## 2. Mandatory Human-in-the-Loop Approval Gates
No autonomous agent, CI job, or evolution loop may bypass human sign-off for:
1. Promoting a candidate checkpoint to production or public Hugging Face release.
2. Merging pull requests into `main` or modifying security/evaluation configs.
3. Granting any dataset or teacher license exception.
4. Publishing external model cards, blog posts, or code releases.
5. Authorizing paid cloud compute spend above pre-set budget caps.
