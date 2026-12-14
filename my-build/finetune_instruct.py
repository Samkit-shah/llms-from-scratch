"""Chapter 7: instruction fine-tune GPT-2 to follow instructions.

Formats 1,100 instruction/response pairs in the Alpaca prompt style, pads
each batch with <|endoftext|>, masks the padding out of the loss (-100), and
fine-tunes ALL weights of a pretrained GPT-2.

Usage:
  python finetune_instruct.py                          # gpt2-medium (355M), as in the book
  python finetune_instruct.py --model "gpt2-small (124M)"
  python finetune_instruct.py --test-mode              # tiny random model, checks plumbing
  python finetune_instruct.py --ask "Rewrite: The cake was eaten by the dog."
"""
import argparse
import json
import time
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from llm.data import get_tokenizer
from llm.gpt2_weights import load_pretrained_gpt2, gpt2_config
from llm.model import GPTModel
from llm.train import (calc_loss_loader, generate, plot_losses, text_to_token_ids,
                       token_ids_to_text, train_model_simple)

ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "checkpoints"


def format_input(entry):
    text = ("Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request."
            f"\n\n### Instruction:\n{entry['instruction']}")
    return text + (f"\n\n### Input:\n{entry['input']}" if entry.get("input") else "")


class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.encoded_texts = [
            tokenizer.encode(format_input(e) + f"\n\n### Response:\n{e['output']}") for e in data
        ]

    def __getitem__(self, i):
        return self.encoded_texts[i]

    def __len__(self):
        return len(self.encoded_texts)


def custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100, allowed_max_length=None, device="cpu"):
    """Pad to the longest item, shift targets by one, and replace all but the
    first padding token in each target with -100 so the loss ignores them
    (the first <|endoftext|> stays so the model learns when to stop)."""
    batch_max = max(len(item) + 1 for item in batch)
    inputs, targets = [], []
    for item in batch:
        padded = item + [pad_token_id] * (batch_max - len(item))
        inp, tgt = torch.tensor(padded[:-1]), torch.tensor(padded[1:])
        pad_positions = torch.nonzero(tgt == pad_token_id).squeeze(-1)
        if pad_positions.numel() > 1:
            tgt[pad_positions[1:]] = ignore_index
        if allowed_max_length is not None:
            inp, tgt = inp[:allowed_max_length], tgt[:allowed_max_length]
        inputs.append(inp)
        targets.append(tgt)
    return torch.stack(inputs).to(device), torch.stack(targets).to(device)


def respond(model, tokenizer, device, entry, context_size, max_new_tokens=256):
    prompt = format_input(entry)
    ids = generate(model, text_to_token_ids(prompt, tokenizer).to(device),
                   max_new_tokens=max_new_tokens, context_size=context_size, eos_id=50256)
    return token_ids_to_text(ids, tokenizer)[len(prompt):].replace("### Response:", "").strip()


def ckpt_path(model_name):
    return CKPT_DIR / f"{model_name.split(' ')[0]}-sft.pth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-medium (355M)",
                    choices=["gpt2-small (124M)", "gpt2-medium (355M)", "gpt2-large (774M)", "gpt2-xl (1558M)"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--test-mode", action="store_true")
    ap.add_argument("--ask", type=str, help="instruction to send to the saved fine-tuned model")
    ap.add_argument("--input", type=str, default="", help="optional input text for --ask")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = get_tokenizer()

    if args.ask:
        cfg = gpt2_config(args.model)
        model = GPTModel(cfg)
        model.load_state_dict(torch.load(ckpt_path(args.model), map_location=device))
        model.to(device).eval()
        print(respond(model, tokenizer, device, {"instruction": args.ask, "input": args.input},
                      cfg["context_length"]))
        return

    data = json.loads((ROOT / "data" / "instruction-data.json").read_text(encoding="utf-8"))
    n_train, n_test = int(len(data) * 0.85), int(len(data) * 0.1)
    train_data, test_data = data[:n_train], data[n_train:n_train + n_test]
    val_data = data[n_train + n_test:]
    if args.test_mode:
        train_data, val_data, test_data = train_data[:10], val_data[:10], test_data[:10]
    print(f"Train {len(train_data)} | Val {len(val_data)} | Test {len(test_data)}")

    collate = partial(custom_collate_fn, device=device, allowed_max_length=1024)
    torch.manual_seed(123)
    train_loader = DataLoader(InstructionDataset(train_data, tokenizer), batch_size=8,
                              collate_fn=collate, shuffle=True, drop_last=True)
    val_loader = DataLoader(InstructionDataset(val_data, tokenizer), batch_size=8,
                            collate_fn=collate, shuffle=False, drop_last=False)

    if args.test_mode:
        cfg = {"vocab_size": 50257, "context_length": 120, "drop_rate": 0.0,
               "qkv_bias": False, "emb_dim": 12, "n_layers": 1, "n_heads": 2}
        model = GPTModel(cfg)
    else:
        model, cfg = load_pretrained_gpt2(args.model, models_dir=ROOT / "gpt2")
    model.to(device)

    print("Before fine-tuning:")
    print("  ", respond(model, tokenizer, device, val_data[0], cfg["context_length"], 35)[:200])

    with torch.no_grad():
        print("Initial train loss:", calc_loss_loader(train_loader, model, device, num_batches=5))
        print("Initial val loss:  ", calc_loss_loader(val_loader, model, device, num_batches=5))

    start = time.time()
    torch.manual_seed(123)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005, weight_decay=0.1)
    tl, vl, seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device, num_epochs=args.epochs,
        eval_freq=5, eval_iter=5, start_context=format_input(val_data[0]), tokenizer=tokenizer)
    print(f"Training completed in {(time.time() - start) / 60:.2f} minutes.")
    plot_losses(torch.linspace(0, args.epochs, len(tl)), seen, tl, vl, ROOT / "instruct-loss-plot.png")

    model.eval()
    results = []
    for entry in test_data:
        entry = dict(entry, model_response=respond(model, tokenizer, device, entry, cfg["context_length"]))
        results.append(entry)
    out = ROOT / "instruction-data-with-response.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for e in results[:3]:
        print(f"\n{format_input(e)}\n\nCorrect response:\n>> {e['output']}\n\nModel response:\n>> {e['model_response']}\n" + "-" * 40)

    if not args.test_mode:
        CKPT_DIR.mkdir(exist_ok=True)
        torch.save(model.state_dict(), ckpt_path(args.model))
        print("Saved", ckpt_path(args.model))


if __name__ == "__main__":
    main()
