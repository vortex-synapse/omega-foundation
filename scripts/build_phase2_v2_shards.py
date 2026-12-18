#!/usr/bin/env python3
"""
OMEGA FOUNDATION — Phase 2 v2 Streaming Shard Builder (2.0B Target, 20 GB Disk-Safe).
Uses streaming=True + HF_HOME=/tmp/hf_cache, enforces permissive license policy from
configs/data/phase2_v2_mix.yaml, applies exact/near-dedup + 13-gram decontamination
against ARC-Easy, WinoGrande (allenai/winogrande Parquet), and HellaSwag, writes
uint16 train_stable.bin, val.bin, and decay.bin + dataset_manifest.json + SHA256SUMS,
optionally syncs via --rclone-dest, and cleans up /tmp/hf_cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/hf_cache/datasets")


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hash64(text: str) -> int:
    """64-bit Blake2b digest as compact integer for RAM-safe dedup/13-gram sets."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).digest(), "little")


PERMISSIVE_ROW_LICENSES = {
    "mit",
    "apache-2.0",
    "bsd-3-clause",
    "bsd-2-clause",
    "isc",
    "cc0-1.0",
    "unlicense",
}

DOLMINO_BLOCKED_RE = re.compile(
    r"(?:"
    r"wiki"
    r"|stack[-_ ]?exchange"
    r"|cc[-_ ]?by[-_ ]?sa|cc[-_ ]?sa"
    r"|a?gpl|lgpl"
    r"|proprietary"
    r"|non[-_ ]?commercial"
    r"|(?:^|[^a-z0-9])(?:cc[-_ ]?by[-_ ]?)?nc(?:[-_ ]?(?:sa|nd))?(?:$|[^a-z0-9])"
    r")",
    re.IGNORECASE,
)


def _flatten_metadata_strings(val) -> list[str]:
    """Collect metadata strings while skipping raw document text payloads."""
    out: list[str] = []
    if isinstance(val, str):
        if val.strip():
            out.append(val)
    elif isinstance(val, dict):
        for k, v in val.items():
            if str(k).lower() == "text":
                continue
            out.extend(_flatten_metadata_strings(v))
    elif isinstance(val, (list, tuple)):
        for item in val:
            out.extend(_flatten_metadata_strings(item))
    return out


def is_dolmino_row_permissive(row: dict) -> bool:
    """Return False if Dolmino source/license metadata indicates Wiki/SE/CC-BY-SA/GPL/NC/proprietary."""
    meta_parts: list[str] = []
    for key in ("source", "license", "subset", "dataset", "collection", "url", "domain"):
        if key in row:
            meta_parts.extend(_flatten_metadata_strings(row.get(key)))
    for container_key in ("metadata", "attributes"):
        if container_key in row:
            meta_parts.extend(_flatten_metadata_strings(row.get(container_key)))
    if not meta_parts:
        return True
    combined = " ".join(meta_parts)
    return DOLMINO_BLOCKED_RE.search(combined) is None


def extract_text(row: dict, preferred_field: str | None) -> str:
    """Extract text from flat fields, nested ChatML turns, or arbitrary string columns."""
    if preferred_field:
        val = row.get(preferred_field)
        if isinstance(val, str) and val.strip():
            return val.strip()

    for chat_key in ("messages", "conversations", "dialog"):
        turns = row.get(chat_key)
        if isinstance(turns, list) and turns:
            lines = []
            for turn in turns:
                if isinstance(turn, dict):
                    role = str(turn.get("role") or turn.get("from") or "").strip()
                    content = str(turn.get("content") or turn.get("value") or "").strip()
                    if content:
                        lines.append(f"{role}: {content}" if role else content)
                elif isinstance(turn, str) and turn.strip():
                    lines.append(turn.strip())
            if lines:
                return "\n".join(lines)

    parts = [
        str(row[k]).strip()
        for k in ("text", "content", "instruction", "input", "output", "query", "utterance", "cs_query")
        if isinstance(row.get(k), str) and str(row[k]).strip()
    ]
    if parts:
        return "\n".join(parts)

    fallback = [v.strip() for v in row.values() if isinstance(v, str) and v.strip()]
    return "\n".join(fallback)


def validate_licenses(mix_cfg: dict) -> None:
    """Ensure every source carries an explicitly permitted license and no blocked terms."""
    policy = mix_cfg["license_policy"]
    allowed = set(policy["allowed_licenses"])
    blocked = {b.lower() for b in policy["blocked_terms"]}
    for phase_key in ("stable_phase", "decay_phase"):
        for src in mix_cfg[phase_key]["sources"]:
            lic = src["license"]
            if lic not in allowed or any(b in lic.lower() or b in src["dataset"].lower() for b in blocked):
                raise ValueError(f"License policy violation on {src['id']} ({src['dataset']}): {lic}")


def build_eval_13gram_index() -> set[int]:
    """Build 13-gram hash index from ARC-Easy, WinoGrande (allenai/winogrande Parquet), and HellaSwag validation splits."""
    from datasets import load_dataset

    ngrams: set[int] = set()
    specs = [
        ("allenai/ai2_arc", "ARC-Easy", "validation", lambda r: f"{r['question']} {' '.join(r['choices']['text'])}"),
        ("allenai/winogrande", "winogrande_xl", "validation", lambda r: f"{r['sentence']} {r['option1']} {r['option2']}"),
        ("Rowan/hellaswag", None, "validation", lambda r: f"{r['ctx']} {' '.join(r['endings'])}"),
    ]
    for ds_name, subset, split, fmt in specs:
        try:
            ds = load_dataset(ds_name, subset, split=split, streaming=True)
            for idx, row in enumerate(ds):
                words = fmt(row).lower().split()
                for i in range(max(0, len(words) - 12)):
                    ngrams.add(hash64(" ".join(words[i : i + 13])))
                if idx >= 5000:
                    break
        except Exception as exc:
            print(f"[decontam] Warning: skipping {ds_name} ({exc})", flush=True)
    print(f"[decontam] Indexed {len(ngrams):,} 13-gram hashes from eval benchmarks.", flush=True)
    return ngrams


def is_contaminated(text: str, eval_ngrams: set[int]) -> bool:
    """Return True if any 13-gram in text matches protected eval benchmarks."""
    if not eval_ngrams:
        return False
    words = text.lower().split()
    if len(words) < 13:
        return False
    for i in range(0, len(words) - 12, 4):
        if hash64(" ".join(words[i : i + 13])) in eval_ngrams:
            return True
    return False


def sync_to_rclone_dest(local_dir: Path, remote_dest: str) -> None:
    """Check existing rclone remote prefix and upload directory without recreating remotes."""
    if ":" not in remote_dest:
        raise ValueError(f"Expected '<remote>:<path>', got '{remote_dest}'")
    prefix = f"{remote_dest.split(':', 1)[0].strip()}:"
    listed = subprocess.run(["rclone", "listremotes"], check=True, capture_output=True, text=True)
    remotes = {ln.strip() for ln in listed.stdout.splitlines() if ln.strip()}
    if prefix not in remotes:
        raise RuntimeError(f"rclone remote '{prefix}' not found in {sorted(remotes)}")
    subprocess.run(
        [
            "rclone",
            "copy",
            str(local_dir),
            remote_dest,
            "--transfers",
            "4",
            "--checksum",
            "--retries",
            "5",
            "--low-level-retries",
            "10",
        ],
        check=True,
    )


def stream_phase_to_bins(
    sources: list[dict],
    target_tokens: int,
    chunk_tokens: int,
    tok,
    eos_id: int,
    eval_ngrams: set[int],
    seen_exact: set[int],
    seen_near: set[int],
    primary_f,
    val_f,
    val_ratio: float,
    seed_offset: int,
    max_epochs: int = 3,
    small_source_max_docs: int = 50_000,
) -> dict:
    """Stream weighted sources in bounded chunks, replay small finite sources in-memory up to max_epochs, and redistribute exhausted quotas."""
    from datasets import load_dataset

    stats = {s["id"]: {"dataset": s["dataset"], "license": s["license"], "docs": 0} for s in sources}
    src_state = {}
    for s in sources:
        sid = s["id"]
        src_state[sid] = {
            "iter": iter(
                load_dataset(
                    s["dataset"],
                    s.get("subset"),
                    data_dir=s.get("data_dir"),
                    split=s["split"],
                    streaming=True,
                )
            ),
            "epoch1_docs": [],
            "total_docs_seen": 0,
            "epochs_completed": 0,
            "replay_idx": 0,
            "exhausted": False,
        }

    dedup_skips = 0
    decontam_skips = 0
    license_skips = 0

    def next_doc_for_source(s: dict) -> str | None:
        nonlocal dedup_skips, decontam_skips, license_skips
        sid = s["id"]
        st = src_state[sid]
        while not st["exhausted"]:
            if st["iter"] is not None:
                try:
                    row = next(st["iter"])
                except StopIteration:
                    st["iter"] = None
                    st["epochs_completed"] += 1
                    if (
                        st["total_docs_seen"] <= small_source_max_docs
                        and len(st["epoch1_docs"]) > 0
                        and st["epochs_completed"] < max_epochs
                    ):
                        st["replay_idx"] = 0
                        print(
                            f"[stream] {sid} reached StopIteration ({len(st['epoch1_docs'])} docs); "
                            f"replaying in-memory (epoch {st['epochs_completed'] + 1}/{max_epochs}).",
                            flush=True,
                        )
                        continue
                    st["exhausted"] = True
                    st["epoch1_docs"].clear()
                    print(f"[stream] {sid} exhausted after {st['epochs_completed']} epoch(s).", flush=True)
                    return None

                if s.get("filter_permissive_licenses"):
                    row_lic = str(row.get("license", "")).strip().lower()
                    if row_lic not in PERMISSIVE_ROW_LICENSES:
                        license_skips += 1
                        continue
                if s.get("filter_permissive_dolmino") and not is_dolmino_row_permissive(row):
                    license_skips += 1
                    continue
                txt = extract_text(row, s.get("text_field"))
                if len(txt) < 64:
                    continue
                h_exact = hash64(txt)
                h_near = hash64(f"{len(txt)//64}:{txt[:256].lower()}")
                if h_exact in seen_exact or h_near in seen_near:
                    dedup_skips += 1
                    continue
                if is_contaminated(txt, eval_ngrams):
                    decontam_skips += 1
                    continue
                seen_exact.add(h_exact)
                seen_near.add(h_near)
                st["total_docs_seen"] += 1
                if st["total_docs_seen"] <= small_source_max_docs:
                    st["epoch1_docs"].append(txt)
                elif st["epoch1_docs"]:
                    st["epoch1_docs"].clear()
                return txt

            # In-memory replay for small finite datasets (zero HTTP requests)
            buf = st["epoch1_docs"]
            if st["replay_idx"] >= len(buf):
                st["epochs_completed"] += 1
                if st["epochs_completed"] >= max_epochs:
                    st["exhausted"] = True
                    st["epoch1_docs"].clear()
                    print(f"[stream] {sid} exhausted after max_epochs={max_epochs}.", flush=True)
                    return None
                st["replay_idx"] = 0
            txt = buf[st["replay_idx"]]
            st["replay_idx"] += 1
            return txt
        return None

    primary_total = 0
    val_total = 0
    remaining = target_tokens
    chunk_idx = 0

    while remaining > 0:
        cur_chunk_toks = min(remaining, chunk_tokens)
        char_budget_total = int(cur_chunk_toks * 4.5)
        chunk_docs: list[str] = []
        pending_chars = char_budget_total

        while pending_chars > 0:
            active = [s for s in sources if not src_state[s["id"]]["exhausted"]]
            if not active:
                break
            total_w = sum(float(s["weight"]) for s in active)
            if total_w <= 0:
                break
            gained_this_pass = 0
            for s in active:
                sid = s["id"]
                budget = max(2048, int(pending_chars * (float(s["weight"]) / total_w)))
                chars = 0
                while chars < budget:
                    txt = next_doc_for_source(s)
                    if txt is None:
                        break
                    chunk_docs.append(txt)
                    chars += len(txt)
                    stats[sid]["docs"] += 1
                gained_this_pass += chars
                print(
                    f"[stream] {sid} chunk={chunk_idx} docs={stats[sid]['docs']} chars={chars:,}",
                    flush=True,
                )
            if gained_this_pass == 0:
                break
            pending_chars -= gained_this_pass

        if not chunk_docs:
            break

        random.Random(seed_offset + chunk_idx).shuffle(chunk_docs)
        ids: list[int] = []
        for doc in chunk_docs:
            ids.extend(tok.encode(doc).ids)
            ids.append(eos_id)
            if len(ids) >= cur_chunk_toks:
                break

        arr = np.asarray(ids[:cur_chunk_toks], dtype=np.uint16)
        if val_f is not None and val_ratio > 0.0:
            split_idx = max(1, int(len(arr) * (1.0 - val_ratio)))
            p_arr, v_arr = arr[:split_idx], arr[split_idx:]
            p_arr.tofile(primary_f)
            v_arr.tofile(val_f)
            primary_total += int(len(p_arr))
            val_total += int(len(v_arr))
            remaining -= int(len(arr))
        else:
            arr.tofile(primary_f)
            primary_total += int(len(arr))
            remaining -= int(len(arr))

        print(
            f"[chunk {chunk_idx}] primary={primary_total:,} val={val_total:,} "
            f"dedup_skips={dedup_skips} decontam_skips={decontam_skips} license_skips={license_skips}",
            flush=True,
        )
        chunk_idx += 1
        del chunk_docs, ids, arr

    return {
        "primary_tokens": primary_total,
        "val_tokens": val_total,
        "dedup_skips": dedup_skips,
        "decontam_skips": decontam_skips,
        "license_skips": license_skips,
        "sources": stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="OMEGA Phase 2 v2 streaming uint16 shard builder")
    parser.add_argument("--mix-config", type=Path, default=Path("configs/data/phase2_v2_mix.yaml"))
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/phase2_v2_data"))
    parser.add_argument("--stable-tokens", type=int, default=None)
    parser.add_argument("--decay-tokens", type=int, default=None)
    parser.add_argument("--chunk-tokens", type=int, default=25_000_000)
    parser.add_argument("--val-ratio", type=float, default=0.01)
    parser.add_argument(
        "--only-phase",
        choices=["all", "stable", "decay"],
        default="all",
        help="Build both phases ('all') or rebuild only 'stable' or 'decay' without touching the other shard",
    )
    parser.add_argument("--rclone-dest", default="gdrive_models:omega-foundation/datasets/phase2_v2_2b_48k")
    parser.add_argument("--skip-sync", action="store_true")
    args = parser.parse_args()

    import yaml
    from tokenizers import Tokenizer

    mix_cfg = yaml.safe_load(args.mix_config.read_text(encoding="utf-8"))
    validate_licenses(mix_cfg)
    if not args.tokenizer_path.is_file():
        raise FileNotFoundError(f"Missing --tokenizer-path: {args.tokenizer_path}")

    tok = Tokenizer.from_file(str(args.tokenizer_path))
    if tok.get_vocab_size() > 65535:
        raise ValueError("Vocab size exceeds uint16 max (65535)")
    found_eos = tok.token_to_id("<|eos|>")
    eos_id = found_eos if found_eos is not None else 0

    run_stable = args.only_phase in ("all", "stable")
    run_decay = args.only_phase in ("all", "decay")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stable_bin = args.out_dir / "train_stable.bin"
    val_bin = args.out_dir / "val.bin"
    decay_bin = args.out_dir / "decay.bin"
    targets_to_reset = []
    if run_stable:
        targets_to_reset.extend([stable_bin, val_bin])
    if run_decay:
        targets_to_reset.append(decay_bin)
    for fp in targets_to_reset:
        if fp.exists():
            fp.unlink()

    stable_target = args.stable_tokens or int(mix_cfg["stable_phase"]["target_tokens"])
    decay_target = args.decay_tokens or int(mix_cfg["decay_phase"]["target_tokens"])

    manifest_path = args.out_dir / "dataset_manifest.json"
    existing_manifest: dict = {}
    if args.only_phase != "all" and manifest_path.is_file():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing_manifest = {}

    sums_path = args.out_dir / "SHA256SUMS"
    preserved_sums: dict[str, str] = {}
    if args.only_phase != "all" and sums_path.is_file():
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                preserved_sums[parts[1].lstrip("*")] = parts[0]

    try:
        eval_ngrams = build_eval_13gram_index()
        seen_exact: set[int] = set()
        seen_near: set[int] = set()

        shards_manifest = dict(existing_manifest.get("shards", {})) if args.only_phase != "all" else {}
        manifest: dict = {
            "mix_config": str(args.mix_config),
            "dtype": "uint16",
            "tokenizer": {"path": str(args.tokenizer_path), "sha256": sha256_file(args.tokenizer_path)},
            "shards": shards_manifest,
        }
        if args.only_phase != "all":
            if "stable_phase" in existing_manifest:
                manifest["stable_phase"] = existing_manifest["stable_phase"]
            if "decay_phase" in existing_manifest:
                manifest["decay_phase"] = existing_manifest["decay_phase"]

        if run_stable:
            with stable_bin.open("ab") as sf, val_bin.open("ab") as vf:
                stable_stats = stream_phase_to_bins(
                    sources=mix_cfg["stable_phase"]["sources"],
                    target_tokens=stable_target,
                    chunk_tokens=args.chunk_tokens,
                    tok=tok,
                    eos_id=eos_id,
                    eval_ngrams=eval_ngrams,
                    seen_exact=seen_exact,
                    seen_near=seen_near,
                    primary_f=sf,
                    val_f=vf,
                    val_ratio=args.val_ratio,
                    seed_offset=42,
                )
            shards_manifest["train_stable_bin"] = {
                "tokens": stable_stats["primary_tokens"],
                "sha256": sha256_file(stable_bin),
            }
            shards_manifest["val_bin"] = {
                "tokens": stable_stats["val_tokens"],
                "sha256": sha256_file(val_bin),
            }
            manifest["stable_phase"] = stable_stats

        if run_decay:
            with decay_bin.open("ab") as df:
                decay_stats = stream_phase_to_bins(
                    sources=mix_cfg["decay_phase"]["sources"],
                    target_tokens=decay_target,
                    chunk_tokens=args.chunk_tokens,
                    tok=tok,
                    eos_id=eos_id,
                    eval_ngrams=eval_ngrams,
                    seen_exact=seen_exact,
                    seen_near=seen_near,
                    primary_f=df,
                    val_f=None,
                    val_ratio=0.0,
                    seed_offset=10042,
                )
            shards_manifest["decay_bin"] = {
                "tokens": decay_stats["primary_tokens"],
                "sha256": sha256_file(decay_bin),
            }
            manifest["decay_phase"] = decay_stats

        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        for fp in sorted(args.out_dir.iterdir()):
            if fp.is_file() and fp.name != "SHA256SUMS":
                preserved_sums[fp.name] = sha256_file(fp)
        sums = [f"{preserved_sums[name]}  {name}" for name in sorted(preserved_sums)]
        sums_path.write_text("\n".join(sums) + "\n", encoding="utf-8")

        if not args.skip_sync and args.rclone_dest.strip():
            sync_to_rclone_dest(args.out_dir, args.rclone_dest.strip())
    finally:
        shutil.rmtree("/tmp/hf_cache", ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
