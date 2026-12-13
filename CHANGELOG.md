# Changelog

## [0.2.1] - 2026-12-12 (Expert Cross-Check & Audit Rebuild)
- Removed all stale v1 `OMEGA-Tiny` and `15 GB Drive` leftovers across docs 02–20.
- Unified `docs/03_FEASIBILITY_AND_COMPUTE_ANALYSIS.md` into a single verified model table (`OMEGA-10M` → `OMEGA-3B`).
- Upgraded `scripts/verify_model_specs.py` to load and assert exact parameter counts directly against `configs/models/*.json`.
- Added starter `configs/training/t4_ddp_10m.yaml` and `configs/guard/policy_v1.yaml`.
- Removed `<your-org>` placeholder from `Cargo.toml` and verified zero broken links or placeholders.

## [0.2.0] - 2026-12-12 (Hybrid Master Plan)
- Merged OMEGA FOUNDATION + OMEGA INTELLIGENCE (Anti-Hallucination, 7-Category Memory, Reasoning) + OMEGA JARVIS (10 Agents + OMEGA GUARD).
- Added verified `OMEGA-10M` (32K) and `OMEGA-100M` (32K vs 48K) configs and executable verifier.
- Added Mamba-3 (ICLR 2026) architecture audit, Top 5 Kaggle T4 x2 teacher ensemble + `llama-server` dual-T4 recipe, and exact hardware topology (N3540, Redmi 12 5G, Oracle Cloud, Cloudflare, 2 TB Google Drive).
- Added `DECISIONS.md` and `CHANGELOG.md`.
