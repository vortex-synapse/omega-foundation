#!/usr/bin/env python3
"""
OMEGA FOUNDATION — Qualitative Generation Probe.
Loads configs/models/omega-10m.json, a trained Byte-Level BPE tokenizer, and a
.safetensors or .pt checkpoint, then runs top-k / temperature autoregressive
generation on English, Hindi, and Hinglish prompts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from train_omega_10m import build_omega_model  # noqa: E402

PROBES = {
    "English": "Foundation models trained from scratch",
    "Hindi": "स्वतंत्र एआई मॉडल के लिए",
    "Hinglish": "Aaj hum model training ke bare mein",
}


def load_weights(model, ckpt_path: Path, device) -> None:
    """Load state_dict from .safetensors or .pt checkpoint."""
    import torch

    if ckpt_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(ckpt_path), device=str(device))
    else:
        payload = torch.load(ckpt_path, map_location=device, weights_only=True)
        state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state)


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    top_k: int,
    temperature: float,
    max_seq_len: int,
    device,
) -> str:
    """Autoregressive top-k / temperature sampling."""
    import torch
    import torch.nn.functional as F

    eos_id = tokenizer.token_to_id("<|eos|>")
    ids = tokenizer.encode(prompt).ids
    if not ids:
        ids = [eos_id if eos_id is not None else 0]
    x = torch.tensor([ids], dtype=torch.long, device=device)

    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            x_cond = x[:, -max_seq_len:]
            logits = model(x_cond)[:, -1, :] / max(temperature, 1e-5)
            if top_k > 0:
                vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < vals[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            x = torch.cat((x, next_id), dim=1)
            if eos_id is not None and int(next_id.item()) == eos_id:
                break

    return tokenizer.decode(x[0].tolist())


def main() -> int:
    parser = argparse.ArgumentParser(description="OMEGA qualitative generation probe")
    parser.add_argument("--config", type=Path, default=Path("configs/models/omega-10m.json"))
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/kaggle/working/phase1_data/tok_ablation/omega_tok_32768.json"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/kaggle/working/run_omega_10m_v01/omega-10m-scratch-v0.1.safetensors"),
    )
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    import torch
    from tokenizers import Tokenizer

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_omega_model(cfg).to(device)
    load_weights(model, args.checkpoint, device)
    tok = Tokenizer.from_file(str(args.tokenizer))

    for lang, prompt in PROBES.items():
        out = generate_text(
            model=model,
            tokenizer=tok,
            prompt=prompt,
            max_new_tokens=args.max_new_tokens,
            top_k=args.top_k,
            temperature=args.temperature,
            max_seq_len=int(cfg["max_seq_len"]),
            device=device,
        )
        print(f"=== {lang} ===\nPrompt: {prompt}\nOutput: {out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
