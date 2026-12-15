#!/usr/bin/env python3
"""
OMEGA FOUNDATION — Baseline Perplexity & Zero-Shot Benchmark Evaluator.
Loads any OMEGA SafeTensors (or .pt) checkpoint + tokenizer JSON, computes:
  1. Per-domain held-out perplexity (English, Hindi non-Wiki, Hinglish, Math, Code)
  2. Lightweight zero-shot log-likelihood accuracy on ARC-Easy, PIQA, and HellaSwag
Writes structured JSON to --out-json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from generate_omega import load_weights  # noqa: E402
from train_omega_10m import build_omega_model  # noqa: E402

DOMAIN_SOURCES = {
    "en": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
    "hi_web": ("HuggingFaceFW/fineweb-2", "hin_Deva", "train", "text"),
    "hinglish": ("MayurChawla/hinglish-instruct-dataset", None, "train", None),
    "math": ("HuggingFaceTB/finemath", "finemath-4plus", "train", "text"),
    "code": ("HuggingFaceTB/stack-edu", "Python", "train", "text"),
}


def extract_text(row: dict, preferred_field: str | None) -> str:
    """Extract readable text from a dataset row."""
    if preferred_field and isinstance(row.get(preferred_field), str):
        return row[preferred_field].strip()
    parts = [
        str(row[k]).strip()
        for k in ("text", "content", "instruction", "input", "output", "query", "utterance", "cs_query")
        if isinstance(row.get(k), str) and str(row[k]).strip()
    ]
    return "\n".join(parts)


def compute_domain_ppl(
    model, tok, dataset_spec: tuple[str, str | None, str, str | None], max_samples: int, seq_len: int, device
) -> dict:
    """Compute token-weighted perplexity on streamed held-out samples."""
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset

    ds_name, subset, split, field = dataset_spec
    total_nll = 0.0
    total_toks = 0
    docs_used = 0

    try:
        ds = load_dataset(ds_name, subset, split=split, streaming=True)
        for row in ds:
            txt = extract_text(row, field)
            if len(txt) < 40:
                continue
            ids = tok.encode(txt).ids[:seq_len]
            if len(ids) < 16:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    logits = model(x)
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
            total_nll += float(loss.item())
            total_toks += y.numel()
            docs_used += 1
            if docs_used >= max_samples:
                break
    except Exception as exc:
        return {"status": "error", "error": str(exc), "docs": docs_used}

    if total_toks == 0:
        return {"status": "empty", "docs": 0}
    mean_loss = total_nll / total_toks
    return {
        "status": "ok",
        "docs": docs_used,
        "tokens": total_toks,
        "loss": round(mean_loss, 4),
        "ppl": round(math.exp(min(mean_loss, 20.0)), 2),
    }


def score_continuation(model, tok, prompt: str, choice: str, max_seq_len: int, device) -> float:
    """Return length-normalized mean log-probability of choice conditioned on prompt."""
    import torch
    import torch.nn.functional as F

    p_ids = tok.encode(prompt).ids
    c_ids = tok.encode(" " + choice.strip()).ids
    if not c_ids:
        return float("-inf")
    full = (p_ids + c_ids)[-max_seq_len:]
    c_len = min(len(c_ids), len(full) - 1)
    if c_len <= 0:
        return float("-inf")

    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full[1:]], dtype=torch.long, device=device)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(x)
            log_probs = F.log_softmax(logits, dim=-1)
            tok_lp = log_probs[0, -c_len:, :].gather(-1, y[0, -c_len:].unsqueeze(-1)).squeeze(-1)
    return float(tok_lp.mean().item())


def eval_arc_easy(model, tok, max_samples: int, max_seq_len: int, device) -> dict:
    from datasets import load_dataset

    correct = 0
    total = 0
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation", streaming=True)
        for row in ds:
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            ans = row["answerKey"]
            if ans not in labels:
                continue
            gold_idx = labels.index(ans)
            prompt = f"Question: {row['question']}\nAnswer:"
            scores = [score_continuation(model, tok, prompt, c, max_seq_len, device) for c in texts]
            if int(max(range(len(scores)), key=lambda i: scores[i])) == gold_idx:
                correct += 1
            total += 1
            if total >= max_samples:
                break
    except Exception as exc:
        return {"status": "error", "error": str(exc), "samples": total}
    return {"status": "ok", "samples": total, "acc": round(correct / max(total, 1), 4)}


def eval_piqa(model, tok, max_samples: int, max_seq_len: int, device) -> dict:
    from datasets import load_dataset

    correct = 0
    total = 0
    try:
        ds = load_dataset("ybisk/piqa", split="validation", streaming=True)
        for row in ds:
            gold = int(row["label"])
            if gold not in (0, 1):
                continue
            prompt = f"Goal: {row['goal']}\nSolution:"
            scores = [
                score_continuation(model, tok, prompt, row["sol1"], max_seq_len, device),
                score_continuation(model, tok, prompt, row["sol2"], max_seq_len, device),
            ]
            if (1 if scores[1] > scores[0] else 0) == gold:
                correct += 1
            total += 1
            if total >= max_samples:
                break
    except Exception as exc:
        return {"status": "error", "error": str(exc), "samples": total}
    return {"status": "ok", "samples": total, "acc": round(correct / max(total, 1), 4)}


def eval_hellaswag(model, tok, max_samples: int, max_seq_len: int, device) -> dict:
    from datasets import load_dataset

    correct = 0
    total = 0
    try:
        ds = load_dataset("Rowan/hellaswag", split="validation", streaming=True)
        for row in ds:
            if not str(row.get("label", "")).isdigit():
                continue
            gold = int(row["label"])
            prompt = row["ctx"]
            scores = [score_continuation(model, tok, prompt, end, max_seq_len, device) for end in row["endings"]]
            if int(max(range(len(scores)), key=lambda i: scores[i])) == gold:
                correct += 1
            total += 1
            if total >= max_samples:
                break
    except Exception as exc:
        return {"status": "error", "error": str(exc), "samples": total}
    return {"status": "ok", "samples": total, "acc": round(correct / max(total, 1), 4)}


def main() -> int:
    parser = argparse.ArgumentParser(description="OMEGA Baseline Perplexity & Zero-Shot Evaluator")
    parser.add_argument("--config", type=Path, default=Path("configs/models/omega-100m-48k.json"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--out-json", type=Path, default=Path("/kaggle/working/eval_baseline.json"))
    args = parser.parse_args()

    import torch
    from tokenizers import Tokenizer

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_omega_model(cfg).to(device)
    load_weights(model, args.checkpoint, device)
    model.eval()
    tok = Tokenizer.from_file(str(args.tokenizer))
    max_seq_len = min(args.seq_len, int(cfg["max_seq_len"]))

    ppl_results = {
        domain: compute_domain_ppl(model, tok, spec, args.max_samples, max_seq_len, device)
        for domain, spec in DOMAIN_SOURCES.items()
    }
    zeroshot_results = {
        "arc_easy": eval_arc_easy(model, tok, args.max_samples, max_seq_len, device),
        "piqa": eval_piqa(model, tok, args.max_samples, max_seq_len, device),
        "hellaswag": eval_hellaswag(model, tok, args.max_samples, max_seq_len, device),
    }

    report = {
        "model": cfg["name"],
        "checkpoint": str(args.checkpoint),
        "tokenizer": str(args.tokenizer),
        "max_samples": args.max_samples,
        "perplexity": ppl_results,
        "zero_shot": zeroshot_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
