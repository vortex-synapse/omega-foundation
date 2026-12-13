# OMEGA Research Decision Log

| ID | Date | Decision | Status | Rationale |
|---|---|---|---|---|
| ADR-001 | 2026-12-12 | Adopt Hybrid Master Plan (3-Product Ecosystem + TPU/T4 Split + Muon/WSD) | **LOCKED** | Combines long-term JARVIS/Intelligence utility with disciplined SLM compute physics. |
| ADR-002 | 2026-12-12 | Keep HP Pavilion N3540 as thin SSH client; host Rust/DB/GUARD on Oracle Cloud | **LOCKED** | N3540 lacks AVX/AVX2 and caps at 8 GB RAM. |
| ADR-003 | 2026-12-12 | Start with `OMEGA-10M` (32K) + AdamW baseline before Muon+WSD in Phase 2 | **LOCKED** | Prevents 48K embedding trap (80% params at 10M) and proves checkpoint recovery in <10 min. |
| ADR-004 | 2026-12-12 | Restrict teachers to Apache-2.0 / MIT / OpenMDW (`Qwen3.5`, `gpt-oss-20b`, `Nemotron-3`, `DeepSeek-R1`) | **LOCKED** | Excludes Gemma & Llama to preserve clean commercial lineage. |
| ADR-005 | 2026-12-12 | Enforce strict Phase 0 → Phase 1 → Phase 2 exit gates | **LOCKED** | Prevents scope creep into premature MoE, Multimodal, or 10-agent complexity. |
| ADR-006 | 2026-12-13 | Oracle Cloud `E2.1.Micro` (952 MiB RAM) runs lightweight control/sync only; heavy Rust compilation runs in GitHub Actions CI | **LOCKED** | Prevents OOM-killing existing VM services while keeping Rust builds fast and reproducible. |
| ADR-007 | 2026-12-13 | Standardize checkpoint/model sync on existing `gdrive_models:` rclone remote | **LOCKED** | Matches the preconfigured rclone remote on Oracle Cloud without recreating remotes. |
