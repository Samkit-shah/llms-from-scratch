# LLM from scratch

A GPT model built from the ground up in PyTorch, following Sebastian Raschka's
*Build a Large Language Model (From Scratch)*
([rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)).
No Hugging Face `transformers`: every layer is written by hand.

## Layout

| File | Book chapter | What it does |
|---|---|---|
| `llm/data.py` | Ch 2 | Toy regex tokenizer, GPT-2 BPE tokenizer (offline), sliding-window `Dataset` |
| `llm/attention.py` | Ch 3 | Self-attention → scaled dot-product → causal multi-head attention |
| `llm/model.py` | Ch 4 | LayerNorm, GELU, FeedForward, TransformerBlock, `GPTModel`, configs for every GPT-2 size |
| `llm/train.py` | Ch 5 | Next-token loss, training loop, temperature + top-k sampling |
| `llm/gpt2_weights.py` | Ch 5.5 | Loads OpenAI's GPT-2 weights (HF safetensors) into `GPTModel` |
| `pretrain.py` | Ch 5 | Pretrains a 124M-parameter model from random weights on *The Verdict* |
| `generate.py` | Ch 5 | Text generation from your checkpoint or from GPT-2 |
| `finetune_classifier.py` | Ch 6 | Turns GPT-2 into an SMS spam classifier |
| `finetune_instruct.py` | Ch 7 | Instruction-tunes GPT-2 on 1,100 Alpaca-style examples |

## Setup

```bash
pip install torch tiktoken safetensors matplotlib pandas requests
```

## Run

```bash
python pretrain.py                         # ~5 min on a laptop GPU/Apple Silicon, longer on CPU
python generate.py "Every effort moves you"

# These download GPT-2 from huggingface.co on first run (~500 MB for 124M)
python generate.py "Every effort moves you" --gpt2 "gpt2-small (124M)"
python finetune_classifier.py              # downloads the UCI SMS spam dataset
python finetune_classifier.py --classify "You won a free cruise! Reply YES to claim"
python finetune_instruct.py                # gpt2-medium (355M) like the book; add --model "gpt2-small (124M)" for faster
python finetune_instruct.py --ask "Convert 45 kilometers to meters."
```

Both fine-tuning scripts accept `--test-mode`, which runs the whole pipeline
with a tiny random model in seconds. Use it to check your setup.

## Verified against the reference implementation

- `GPTModel` loads the book's `ch04/gpt.py` state dict with all keys matched,
  and the logits are bit-identical (max diff 0.0). Parameter count is 163,009,536.
- GPT-2 tokenizer IDs, the untrained model's output and the pretraining loss curve
  match the book's printed values.
- The weight loader round-trips the GPT-2 checkpoint layout exactly, and the
  Ch 7 collate function produces identical tensors to the book's.
