# 11 — Kaggle Compute Management & Training Runbook

**Quota Assumption Notice:** Treat ~30 GPU hours/week (T4 x2) and ~20 TPU hours/week (TPU v5e-8) as account-specific planning baselines. Always verify live remaining quota via `kaggle quota` or Kaggle Account Settings before launching runs (weekly reset: Saturday 00:00 UTC).

---

## 1. Hard Operational Constraints
- **Max Session Length:** 12 hours (GPU T4 x2) / 9 hours (TPU v5e-8). Plan hard checkpoint + graceful exit at **11h 15m (GPU)** and **8h 15m (TPU)** so `rclone` backup never gets truncated.
- **Interactive Idle Timeout:** **20 minutes** (docs vary 20–60m; always plan for 20m). Never run multi-hour training interactively—always use **Save & Run All** or `kaggle kernels push` headless batch execution.
- **Working Disk Cap (`/kaggle/working`):** **20 GB hard limit**. Never store raw multi-GB datasets in `/kaggle/working` (attach them as read-only Kaggle Datasets or stream from pre-sharded archives), and keep **only 1 local checkpoint** at a time.
- **Google Drive (`gdrive` rclone remote):** Use the existing configured `gdrive` remote—**do NOT recreate it**. Never mount Google Drive as an active high-throughput training disk (FUSE latency starves GPUs and triggers API rate limits). Always train on local Kaggle SSD and sync verified checkpoints asynchronously via `rclone copy`.

## 2. Standardized 12-Step Session Lifecycle

```text
[1. Boot & Verify Quota] -> [2. Pin Deps (uv/pip)] -> [3. Accelerator Diagnostics]
  -> [4. Pull Latest Verified Ckpt from gdrive] -> [5. Sanity Forward/Loss Check]
  -> [6. Train Loop (Timed Boundary)] -> [7. Periodic Atomic Save (every 45–60 min)]
  -> [8. Async rclone copy to gdrive + SHA-256 Verify] -> [9. Prune Old Local Ckpt]
  -> [10. Graceful Stop at T-45m] -> [11. Final Eval + Manifest Push] -> [12. Exit 0]
```

### Key Runbook Commands
- **Accelerator Check:**
  - GPU: `nvidia-smi && python3 -c "import torch; print(torch.cuda.device_count(), torch.cuda.get_device_capability(0))"`
  - TPU: `tpu-info` / `python3 -c "import jax; print(jax.devices())"`
- **Safe Checkpoint Transfer (existing `gdrive` remote):**
  ```bash
  sha256sum /kaggle/working/ckpt_latest/* > /kaggle/working/ckpt_latest/SHA256SUMS
  rclone copy /kaggle/working/ckpt_latest gdrive:omega-foundation/checkpoints/${RUN_ID}/step_${STEP}       --transfers 4 --checksum --retries 5 --low-level-retries 10
  ```
- **Deterministic Resume:** Pull `SHA256SUMS` + checkpoint from `gdrive`, verify hashes (`sha256sum -c`), restore model, optimizer, scheduler, RNG, and exact dataloader shard/offset cursor.
- **Quota Guard:** Keep a `quota_ledger.csv` in the repo tracking every session's start time, accelerator type, tokens processed, and validation loss per hour. Switch accelerator OFF immediately when editing or debugging notebooks.
