"""Chapter 6: fine-tune pretrained GPT-2 into an SMS spam classifier.

Replaces the 50,257-way output head with a 2-way head, freezes everything
except the last transformer block + final LayerNorm, and trains on the
balanced UCI SMS Spam Collection. Classification uses only the LAST token's
output, since with causal attention it's the only one that has seen the
whole message.

Usage:
  python finetune_classifier.py                 # real run (needs GPT-2 weights + dataset)
  python finetune_classifier.py --test-mode     # tiny random model, checks plumbing
  python finetune_classifier.py --classify "You won a free cruise! Reply YES"
"""
import argparse
import io
import time
import zipfile
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from llm.data import get_tokenizer
from llm.gpt2_weights import load_pretrained_gpt2
from llm.model import GPTModel
from llm.train import plot_losses

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "sms_spam"
CKPT = ROOT / "checkpoints" / "spam_classifier.pth"
SPAM_URLS = [
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "https://f001.backblazeb2.com/file/LLMs-from-scratch/sms%2Bspam%2Bcollection.zip",
]


# --------------------------------------------------------------------------- data
def download_spam_data():
    tsv = DATA_DIR / "SMSSpamCollection.tsv"
    if tsv.exists():
        return tsv
    import requests
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in SPAM_URLS:
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                tsv.write_bytes(z.read("SMSSpamCollection"))
            return tsv
        except Exception as e:  # try the backup mirror
            last_err = e
            print(f"Download from {url} failed: {e}")
    raise RuntimeError(f"Could not download the SMS spam dataset: {last_err}")


def prepare_splits(tsv):
    df = pd.read_csv(tsv, sep="\t", header=None, names=["Label", "Text"])
    num_spam = (df["Label"] == "spam").sum()
    ham = df[df["Label"] == "ham"].sample(num_spam, random_state=123)  # balance classes
    df = pd.concat([ham, df[df["Label"] == "spam"]])
    df["Label"] = df["Label"].map({"ham": 0, "spam": 1})

    df = df.sample(frac=1, random_state=123).reset_index(drop=True)
    train_end, val_end = int(len(df) * 0.7), int(len(df) * 0.7) + int(len(df) * 0.1)
    splits = {"train": df[:train_end], "validation": df[train_end:val_end], "test": df[val_end:]}
    for name, part in splits.items():
        part.to_csv(DATA_DIR / f"{name}.csv", index=None)
    return {name: DATA_DIR / f"{name}.csv" for name in splits}


class SpamDataset(Dataset):
    """Tokenize each message, truncate/pad to a fixed length with <|endoftext|>."""

    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.data = pd.read_csv(csv_file)
        encoded = [tokenizer.encode(t) for t in self.data["Text"]]
        self.max_length = max(len(e) for e in encoded) if max_length is None else max_length
        self.encoded_texts = [e[:self.max_length] + [pad_token_id] * (self.max_length - len(e[:self.max_length]))
                              for e in encoded]

    def __getitem__(self, i):
        return (torch.tensor(self.encoded_texts[i], dtype=torch.long),
                torch.tensor(self.data.iloc[i]["Label"], dtype=torch.long))

    def __len__(self):
        return len(self.data)


# --------------------------------------------------------------------------- training
def calc_loss_batch(inp, tgt, model, device):
    logits = model(inp.to(device))[:, -1, :]  # last token only
    return torch.nn.functional.cross_entropy(logits, tgt.to(device))


def calc_loss_loader(loader, model, device, num_batches=None):
    n = len(loader) if num_batches is None else min(num_batches, len(loader))
    total = 0.0
    for i, (inp, tgt) in enumerate(loader):
        if i >= n:
            break
        total += calc_loss_batch(inp, tgt, model, device).item()
    return total / n if n else float("nan")


def calc_accuracy_loader(loader, model, device, num_batches=None):
    model.eval()
    n = len(loader) if num_batches is None else min(num_batches, len(loader))
    correct = seen = 0
    for i, (inp, tgt) in enumerate(loader):
        if i >= n:
            break
        with torch.no_grad():
            pred = model(inp.to(device))[:, -1, :].argmax(dim=-1)
        seen += pred.shape[0]
        correct += (pred == tgt.to(device)).sum().item()
    return correct / seen


def train_classifier_simple(model, train_loader, val_loader, optimizer, device,
                            num_epochs, eval_freq, eval_iter):
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1
    for epoch in range(num_epochs):
        model.train()
        for inp, tgt in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(inp, tgt, model, device)
            loss.backward()
            optimizer.step()
            examples_seen += inp.shape[0]
            global_step += 1
            if global_step % eval_freq == 0:
                model.eval()
                with torch.no_grad():
                    tl = calc_loss_loader(train_loader, model, device, eval_iter)
                    vl = calc_loss_loader(val_loader, model, device, eval_iter)
                model.train()
                train_losses.append(tl)
                val_losses.append(vl)
                print(f"Ep {epoch + 1} (Step {global_step:06d}): Train loss {tl:.3f}, Val loss {vl:.3f}", flush=True)
        ta = calc_accuracy_loader(train_loader, model, device, eval_iter)
        va = calc_accuracy_loader(val_loader, model, device, eval_iter)
        print(f"Training accuracy: {ta * 100:.2f}% | Validation accuracy: {va * 100:.2f}%", flush=True)
        train_accs.append(ta)
        val_accs.append(va)
    return train_losses, val_losses, train_accs, val_accs, examples_seen


def classify_review(text, model, tokenizer, device, max_length, pad_token_id=50256):
    model.eval()
    ids = tokenizer.encode(text)[:min(max_length, model.pos_emb.weight.shape[0])]
    ids += [pad_token_id] * (max_length - len(ids))
    with torch.no_grad():
        logits = model(torch.tensor(ids, device=device).unsqueeze(0))[:, -1, :]
    return "spam" if logits.argmax(dim=-1).item() == 1 else "not spam"


def build_classifier(test_mode):
    if test_mode:
        cfg = {"vocab_size": 50257, "context_length": 120, "drop_rate": 0.0,
               "qkv_bias": False, "emb_dim": 12, "n_layers": 1, "n_heads": 2}
        model = GPTModel(cfg)
    else:
        model, cfg = load_pretrained_gpt2("gpt2-small (124M)", models_dir=ROOT / "gpt2")
    for p in model.parameters():
        p.requires_grad = False
    torch.manual_seed(123)
    model.out_head = torch.nn.Linear(cfg["emb_dim"], 2)  # new, trainable head
    for p in list(model.trf_blocks[-1].parameters()) + list(model.final_norm.parameters()):
        p.requires_grad = True
    return model, cfg


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-mode", action="store_true", help="tiny random model to check the pipeline")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--classify", type=str, help="classify a message with the saved checkpoint")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = get_tokenizer()

    if args.classify:
        state = torch.load(CKPT, map_location=device)
        model, _ = build_classifier(test_mode=False)
        model.load_state_dict(state["model_state_dict"])
        print(classify_review(args.classify, model.to(device), tokenizer, device, state["max_length"]))
        return

    files = prepare_splits(download_spam_data())
    train_ds = SpamDataset(files["train"], tokenizer)
    val_ds = SpamDataset(files["validation"], tokenizer, max_length=train_ds.max_length)
    test_ds = SpamDataset(files["test"], tokenizer, max_length=train_ds.max_length)
    torch.manual_seed(123)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=8)
    test_loader = DataLoader(test_ds, batch_size=8)

    model, cfg = build_classifier(args.test_mode)
    assert train_ds.max_length <= cfg["context_length"]
    model.to(device)

    torch.manual_seed(123)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
    start = time.time()
    tl, vl, ta, va, seen = train_classifier_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=args.epochs, eval_freq=50, eval_iter=5)
    print(f"Training completed in {(time.time() - start) / 60:.2f} minutes.")
    plot_losses(torch.linspace(0, args.epochs, len(tl)), torch.linspace(0, seen, len(tl)),
                tl, vl, ROOT / "classifier-loss-plot.png")

    for name, loader in [("Training", train_loader), ("Validation", val_loader), ("Test", test_loader)]:
        print(f"{name} accuracy: {calc_accuracy_loader(loader, model, device) * 100:.2f}%")

    for msg in ["You are a winner you have been specially selected to receive $1000 cash or a $2000 award.",
                "Hey, just wanted to check if we're still on for dinner tonight? Let me know!"]:
        print(f"{classify_review(msg, model, tokenizer, device, train_ds.max_length):>9} <- {msg}")

    if not args.test_mode:
        CKPT.parent.mkdir(exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(), "max_length": train_ds.max_length}, CKPT)


if __name__ == "__main__":
    main()
