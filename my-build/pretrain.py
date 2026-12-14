"""Chapter 5: pretrain a 124M-parameter GPT from scratch on a short story.

Usage: python pretrain.py [--epochs 10]
Saves checkpoints/model_and_optimizer.pth and loss-plot.png.
"""
import argparse
import time
from pathlib import Path

import torch

from llm.data import create_dataloader_v1, get_tokenizer
from llm.model import GPTModel
from llm.train import generate, plot_losses, text_to_token_ids, token_ids_to_text, train_model_simple

ROOT = Path(__file__).resolve().parent

GPT_CONFIG = {
    "vocab_size": 50257,
    "context_length": 256,  # shortened from 1024 so it trains on a laptop
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=4e-4)
    args = parser.parse_args()

    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text = (ROOT / "data" / "the-verdict.txt").read_text(encoding="utf-8")

    split = int(0.9 * len(text))
    common = dict(batch_size=2, max_length=GPT_CONFIG["context_length"],
                  stride=GPT_CONFIG["context_length"], num_workers=0)
    train_loader = create_dataloader_v1(text[:split], drop_last=True, shuffle=True, **common)
    val_loader = create_dataloader_v1(text[split:], drop_last=False, shuffle=False, **common)

    model = GPTModel(GPT_CONFIG).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    tokenizer = get_tokenizer()

    start = time.time()
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=args.epochs, eval_freq=5, eval_iter=5,
        start_context="Every effort moves you", tokenizer=tokenizer,
    )
    print(f"Training took {(time.time() - start) / 60:.1f} minutes")

    epochs_tensor = torch.linspace(0, args.epochs, len(train_losses))
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses, ROOT / "loss-plot.png")

    (ROOT / "checkpoints").mkdir(exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": GPT_CONFIG},
               ROOT / "checkpoints" / "model_and_optimizer.pth")

    # Section 5.3: same prompt, but sampled with temperature + top-k
    model.eval()
    torch.manual_seed(123)
    ids = generate(model, text_to_token_ids("Every effort moves you", tokenizer).to(device),
                   max_new_tokens=15, context_size=GPT_CONFIG["context_length"],
                   top_k=25, temperature=1.4)
    print("Sampled (top_k=25, temperature=1.4):", token_ids_to_text(ids, tokenizer))


if __name__ == "__main__":
    main()
