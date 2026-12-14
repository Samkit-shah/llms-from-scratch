"""Generate text with either the model you pretrained (pretrain.py) or
OpenAI's GPT-2 weights loaded into the from-scratch model.

  python generate.py "Every effort moves you"
  python generate.py "Every effort moves you" --gpt2 "gpt2-small (124M)"
  python generate.py "The meaning of life is" --gpt2 "gpt2-medium (355M)" --temperature 0.8 --top-k 40
"""
import argparse
from pathlib import Path

import torch

from llm.data import get_tokenizer
from llm.model import GPTModel
from llm.train import generate, text_to_token_ids, token_ids_to_text

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--gpt2", help='e.g. "gpt2-small (124M)"; omit to use checkpoints/model_and_optimizer.pth')
    ap.add_argument("--max-new-tokens", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.gpt2:
        from llm.gpt2_weights import load_pretrained_gpt2
        model, cfg = load_pretrained_gpt2(args.gpt2, models_dir=ROOT / "gpt2")
    else:
        ckpt = torch.load(ROOT / "checkpoints" / "model_and_optimizer.pth", map_location=device)
        cfg = ckpt["config"]
        model = GPTModel(cfg)
        model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    torch.manual_seed(args.seed)
    tok = get_tokenizer()
    ids = generate(model, text_to_token_ids(args.prompt, tok).to(device), args.max_new_tokens,
                   cfg["context_length"], temperature=args.temperature, top_k=args.top_k)
    print(token_ids_to_text(ids, tok))


if __name__ == "__main__":
    main()
