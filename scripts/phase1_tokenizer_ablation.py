#!/usr/bin/env python3
"""
OMEGA FOUNDATION — Phase 1 Tokenizer Vocabulary Ablation (32K vs 48K).
Trains Byte-Level BPE tokenizers with OMEGA special tokens and measures fertility
(tokens/word) across English, Code, Hindi (Devanagari), and Hinglish probes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SPECIAL_TOKENS = [
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|think|>",
    "<|/think|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_resp|>",
    "<|/tool_resp|>",
]

DEFAULT_PROBES = {
    "en": "Foundation models require reproducible data pipelines and strict evaluation.",
    "code": "def exact_params(v: int, d: int) -> int:\n    return v * d + 2 * d\n",
    "hi": "स्वतंत्र भाषा मॉडल के लिए स्वच्छ डेटा और सटीक मूल्यांकन आवश्यक है।",
    "hinglish": "Bhai model ka loss curve smooth hona chahiye aur checkpoint sync fast ho.",
}


def compute_fertility(tokenizer, text: str) -> float:
    """Return average tokens per whitespace-delimited word."""
    words = max(len(text.split()), 1)
    ids = tokenizer.encode(text).ids
    return len(ids) / words


def train_and_evaluate(vocab_size: int, corpus_lines: list[str], out_dir: Path) -> dict:
    """Train a Byte-Level BPE tokenizer and return fertility metrics."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(r" ?[\u0900-\u097F]+| ?[A-Za-z]+|[0-9]{1,3}|\s+|[^\s\u0900-\u097FA-Za-z0-9]+"),
                behavior="isolated",
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(corpus_lines, trainer=trainer)

    out_path = out_dir / f"omega_tok_{vocab_size}.json"
    tok.save(str(out_path))

    fertility = {
        domain: round(compute_fertility(tok, sample), 3)
        for domain, sample in DEFAULT_PROBES.items()
    }
    return {
        "vocab_size": vocab_size,
        "trained_vocab_len": tok.get_vocab_size(),
        "tokenizer_path": str(out_path),
        "fertility": fertility,
    }


def evaluate_existing_tokenizer(tok_path: Path) -> dict:
    """Measure and return fertility metrics for an existing tokenizer JSON."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    fertility = {
        domain: round(compute_fertility(tok, sample), 3)
        for domain, sample in DEFAULT_PROBES.items()
    }
    return {
        "vocab_size": tok.get_vocab_size(),
        "tokenizer_path": str(tok_path),
        "fertility": fertility,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="OMEGA Phase 1 tokenizer ablation")
    parser.add_argument("--vocab-sizes", default="32768,49152")
    parser.add_argument("--corpus", type=Path, default=None, help="Optional UTF-8 training file")
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/tok_ablation"))
    parser.add_argument(
        "--verify-tokenizer",
        type=Path,
        default=None,
        help="Evaluate fertility on an existing tokenizer JSON and exit",
    )
    args = parser.parse_args()

    if args.verify_tokenizer is not None:
        res = evaluate_existing_tokenizer(args.verify_tokenizer)
        print(json.dumps(res, indent=2))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.corpus and args.corpus.is_file():
        corpus_lines = args.corpus.read_text(encoding="utf-8").splitlines()
    else:
        corpus_lines = list(DEFAULT_PROBES.values()) * 20

    vocab_sizes = [int(v.strip()) for v in args.vocab_sizes.split(",") if v.strip()]
    results = [train_and_evaluate(vs, corpus_lines, args.out_dir) for vs in vocab_sizes]
    summary_path = args.out_dir / "ablation_summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
