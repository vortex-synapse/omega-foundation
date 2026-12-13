#!/usr/bin/env python3
"""
OMEGA FOUNDATION — RAM-Safe Streaming uint16 Shard Builder (500M–2B+ Tokens).
Streams FineWeb-Edu (ODC-BY), Wikipedia-HI (CC-BY-SA-4.0), and FineMath-4plus (ODC-BY)
in bounded token chunks (--chunk-tokens, default 25M), deterministically shuffles each
chunk (seed + chunk_idx), encodes with a 49,152/32,768 tokenizer, appends uint16 shards
directly to train.bin (95%) and val.bin (5%) on disk, emits dataset_manifest.json,
and optionally syncs to an existing rclone remote via --rclone-dest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

SOURCES = [
    {
        "id": "fineweb_edu",
        "dataset": "HuggingFaceFW/fineweb-edu",
        "subset": "sample-10BT",
        "split": "train",
        "text_field": "text",
        "license": "ODC-BY-1.0",
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "weight": 0.55,
        "tok_weight": 0.40,
    },
    {
        "id": "wikipedia_hi",
        "dataset": "wikimedia/wikipedia",
        "subset": "20231101.hi",
        "split": "train",
        "text_field": "text",
        "license": "CC-BY-SA-4.0",
        "url": "https://huggingface.co/datasets/wikimedia/wikipedia",
        "weight": 0.25,
        "tok_weight": 0.40,
    },
    {
        "id": "finemath_4plus",
        "dataset": "HuggingFaceTB/finemath",
        "subset": "finemath-4plus",
        "split": "train",
        "text_field": "text",
        "license": "ODC-BY-1.0",
        "url": "https://huggingface.co/datasets/HuggingFaceTB/finemath",
        "weight": 0.20,
        "tok_weight": 0.20,
    },
]


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest without loading entire file into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_to_rclone_dest(local_dir: Path, remote_dest: str) -> None:
    """Verify configured rclone remote prefix exists and copy directory without recreating remotes."""
    if ":" not in remote_dest:
        raise ValueError(f"Expected '<remote>:<path>' for --rclone-dest, got '{remote_dest}'")
    remote_prefix = f"{remote_dest.split(':', 1)[0].strip()}:"
    listed = subprocess.run(["rclone", "listremotes"], check=True, capture_output=True, text=True)
    remotes = {ln.strip() for ln in listed.stdout.splitlines() if ln.strip()}
    if remote_prefix not in remotes:
        raise RuntimeError(
            f"Configured rclone remote '{remote_prefix}' not found in `rclone listremotes` "
            f"({sorted(remotes)}). Refusing to create or modify remotes."
        )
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


def open_source_iterators():
    """Open streaming Hugging Face dataset iterators per source."""
    from datasets import load_dataset

    iters = {}
    for src in SOURCES:
        ds = load_dataset(src["dataset"], src["subset"], split=src["split"], streaming=True)
        iters[src["id"]] = iter(ds)
    return iters


def pull_chunk_docs(
    iters: dict, chunk_char_budget: int, source_stats: dict[str, dict]
) -> dict[str, list[str]]:
    """Pull one bounded character-budgeted chunk per source from streaming iterators."""
    docs_by_src: dict[str, list[str]] = {}
    for src in SOURCES:
        sid = src["id"]
        budget = int(chunk_char_budget * src["weight"])
        chars = 0
        src_docs: list[str] = []
        it = iters[sid]
        while chars < budget:
            try:
                row = next(it)
            except StopIteration:
                from datasets import load_dataset

                it = iter(load_dataset(src["dataset"], src["subset"], split=src["split"], streaming=True))
                iters[sid] = it
                row = next(it)
            text = (row.get(src["text_field"]) or "").strip()
            if len(text) < 64:
                continue
            src_docs.append(text)
            chars += len(text)
        docs_by_src[sid] = src_docs
        source_stats[sid]["docs"] += len(src_docs)
        source_stats[sid]["chars"] += chars
    return docs_by_src


def write_balanced_tokenizer_corpus(
    docs_by_src: dict[str, list[str]],
    corpus_path: Path,
    max_sample_chars: int = 40_000_000,
) -> dict[str, float]:
    """Write a balanced 40% EN / 40% HI / 20% Math char-budget sample and assert >=25% Devanagari."""
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    total_chars = 0
    deva_chars = 0
    written_chars: dict[str, int] = {}

    with corpus_path.open("w", encoding="utf-8") as cf:
        for src in SOURCES:
            sid = src["id"]
            src_docs = docs_by_src[sid]
            if not src_docs:
                raise RuntimeError(f"No documents streamed for source {sid}")
            budget = int(max_sample_chars * src["tok_weight"])
            used = 0
            idx = 0
            while used < budget:
                line = src_docs[idx % len(src_docs)].replace("\n", " ") + "\n"
                nchars = len(line)
                cf.write(line)
                used += nchars
                total_chars += nchars
                deva_chars += sum(1 for ch in line if "\u0900" <= ch <= "\u097f")
                idx += 1
                if idx > len(src_docs) * 20:
                    break
            written_chars[sid] = used

    deva_ratio = deva_chars / max(total_chars, 1)
    if deva_ratio < 0.25:
        raise AssertionError(f"Devanagari share {deva_ratio:.3f} < 0.25 in {corpus_path}")
    return {"devanagari_char_share": round(deva_ratio, 4), **{f"chars_{k}": v for k, v in written_chars.items()}}


def append_chunk_uint16(
    docs: list[str],
    tok,
    eos_id: int,
    train_f,
    val_f,
    remaining_tokens: int,
    val_ratio: float = 0.05,
) -> tuple[int, int]:
    """Encode a shuffled chunk into uint16 and append 95/5 directly to disk."""
    chunk_ids: list[int] = []
    for doc in docs:
        chunk_ids.extend(tok.encode(doc).ids)
        chunk_ids.append(eos_id)
        if len(chunk_ids) >= remaining_tokens:
            break

    arr = np.asarray(chunk_ids[:remaining_tokens], dtype=np.uint16)
    split_idx = max(1, int(len(arr) * (1.0 - val_ratio)))
    train_arr = arr[:split_idx]
    val_arr = arr[split_idx:]
    train_arr.tofile(train_f)
    val_arr.tofile(val_f)
    return int(len(train_arr)), int(len(val_arr))


def main() -> int:
    parser = argparse.ArgumentParser(description="OMEGA RAM-safe streaming uint16 shard builder")
    parser.add_argument("--target-tokens", type=int, default=15_000_000)
    parser.add_argument("--chunk-tokens", type=int, default=25_000_000, help="Max tokens buffered per chunk")
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/phase1_data"))
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--tokenizer-path", type=Path, default=None, help="Pre-trained tokenizer JSON to reuse")
    parser.add_argument("--tok-sample-chars", type=int, default=40_000_000)
    parser.add_argument("--rclone-dest", default=os.environ.get("OMEGA_RCLONE_DATASET_DEST", ""))
    args = parser.parse_args()

    from tokenizers import Tokenizer

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_bin = args.out_dir / "train.bin"
    val_bin = args.out_dir / "val.bin"
    if train_bin.exists():
        train_bin.unlink()
    if val_bin.exists():
        val_bin.unlink()

    if args.tokenizer_path is not None and not args.tokenizer_path.is_file():
        raise FileNotFoundError(f"Missing --tokenizer-path: {args.tokenizer_path}")

    source_stats = {
        s["id"]: {"dataset": s["dataset"], "subset": s["subset"], "license": s["license"], "url": s["url"], "docs": 0, "chars": 0}
        for s in SOURCES
    }
    iters = open_source_iterators()
    tok_sample_stats: dict[str, float] = {}
    selected_tok = args.tokenizer_path

    train_tokens_total = 0
    val_tokens_total = 0
    remaining = args.target_tokens
    chunk_idx = 0
    tok = None
    eos_id = 0

    with train_bin.open("ab") as tf, val_bin.open("ab") as vf:
        while remaining > 0:
            this_chunk_tokens = min(remaining, args.chunk_tokens)
            docs_by_src = pull_chunk_docs(iters, int(this_chunk_tokens * 4.5), source_stats)

            if selected_tok is None:
                corpus_path = args.out_dir / "tok_sample" / "corpus.txt"
                tok_out_dir = args.out_dir / "tok_ablation"
                tok_sample_stats = write_balanced_tokenizer_corpus(
                    docs_by_src=docs_by_src,
                    corpus_path=corpus_path,
                    max_sample_chars=args.tok_sample_chars,
                )
                vocab_list = sorted({32768, 49152, args.vocab_size})
                ablation_script = Path(__file__).resolve().parent / "phase1_tokenizer_ablation.py"
                subprocess.run(
                    [
                        sys.executable,
                        str(ablation_script),
                        "--vocab-sizes",
                        ",".join(str(v) for v in vocab_list),
                        "--corpus",
                        str(corpus_path),
                        "--out-dir",
                        str(tok_out_dir),
                    ],
                    check=True,
                )
                selected_tok = tok_out_dir / f"omega_tok_{args.vocab_size}.json"
                ablation_src = tok_out_dir / "ablation_summary.json"
                (args.out_dir / "tokenizer_ablation_report.json").write_text(
                    ablation_src.read_text(encoding="utf-8"), encoding="utf-8"
                )

            if tok is None:
                tok = Tokenizer.from_file(str(selected_tok))
                if tok.get_vocab_size() > 65535:
                    raise ValueError(f"Vocab size {tok.get_vocab_size()} exceeds uint16 max (65535)")
                found_eos = tok.token_to_id("<|eos|>")
                eos_id = found_eos if found_eos is not None else 0

            chunk_docs: list[str] = []
            for src in SOURCES:
                chunk_docs.extend(docs_by_src[src["id"]])
            random.Random(42 + chunk_idx).shuffle(chunk_docs)

            tr_n, va_n = append_chunk_uint16(chunk_docs, tok, eos_id, tf, vf, this_chunk_tokens)
            train_tokens_total += tr_n
            val_tokens_total += va_n
            remaining -= tr_n + va_n
            print(
                f"[chunk {chunk_idx}] train+={tr_n:,} val+={va_n:,} | "
                f"total={train_tokens_total + val_tokens_total:,}/{args.target_tokens:,}"
            )
            chunk_idx += 1
            del docs_by_src, chunk_docs

    manifest = {
        "dtype": "uint16",
        "shuffle_seed": 42,
        "chunk_tokens": args.chunk_tokens,
        "chunks_written": chunk_idx,
        "tokenizer": {
            "path": str(selected_tok),
            "vocab_size": tok.get_vocab_size() if tok else args.vocab_size,
            "sha256": sha256_file(selected_tok),
        },
        "tok_sample": tok_sample_stats,
        "shards": {
            "train_bin": {"path": str(train_bin), "tokens": train_tokens_total, "sha256": sha256_file(train_bin)},
            "val_bin": {"path": str(val_bin), "tokens": val_tokens_total, "sha256": sha256_file(val_bin)},
        },
        "total_tokens": train_tokens_total + val_tokens_total,
        "sources": source_stats,
    }
    (args.out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))

    if args.rclone_dest.strip():
        sync_to_rclone_dest(args.out_dir, args.rclone_dest.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
