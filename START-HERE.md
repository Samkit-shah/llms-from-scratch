# Start here: my LLMs-from-scratch study fork

My fork of [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch), the code for *Build a Large Language Model (From Scratch)*, set up for learning in Google Colab.

**Learning hub and progress tracker:** https://claude.ai/artifact/EuQ98JkddjuFHPAzgzFBeH

## The route

| Stop | Chapter | Working copy | My from-scratch code |
|---|---|---|---|
| A | PyTorch primer (optional warm-up) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Samkit-shah/LLMs-from-scratch/blob/main/colab/appendix-A-part1.ipynb) | — |
| 2 | Working with text data | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Samkit-shah/LLMs-from-scratch/blob/main/colab/ch02.ipynb) | [`llm/data.py`](my-build/llm/data.py) |
| 3 | Coding attention mechanisms | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Samkit-shah/LLMs-from-scratch/blob/main/colab/ch03.ipynb) | [`llm/attention.py`](my-build/llm/attention.py) |
| 4 | Implementing a GPT model | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Samkit-shah/LLMs-from-scratch/blob/main/colab/ch04.ipynb) | [`llm/model.py`](my-build/llm/model.py) |
| 5 | Pretraining on unlabeled data | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Samkit-shah/LLMs-from-scratch/blob/main/colab/ch05.ipynb) | [`llm/train.py`](my-build/llm/train.py), [`pretrain.py`](my-build/pretrain.py) |
| D | Better training loops (optional) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Samkit-shah/LLMs-from-scratch/blob/main/colab/appendix-D.ipynb) | — |
| 6 | Fine-tuning for classification | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Samkit-shah/LLMs-from-scratch/blob/main/colab/ch06.ipynb) | [`finetune_classifier.py`](my-build/finetune_classifier.py) |
| E | LoRA fine-tuning (optional) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Samkit-shah/LLMs-from-scratch/blob/main/colab/appendix-E.ipynb) | — |
| 7 | Fine-tuning to follow instructions | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Samkit-shah/LLMs-from-scratch/blob/main/colab/ch07.ipynb) | [`finetune_instruct.py`](my-build/finetune_instruct.py) |
| ✓ | Run my build end to end | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Samkit-shah/LLMs-from-scratch/blob/main/my-build/run_in_colab.ipynb) | [`my-build/`](my-build/) |

Chapter 1 is reading only, from the book.

## How it works

- **`colab/`** holds working copies of the book's notebooks. Each starts with a setup cell that clones this fork and moves into the chapter's folder, so `previous_chapters.py`, `gpt_download.py` and the datasets all resolve. **Run that cell first.**
- **The original chapter folders are untouched**, so you can still pull upstream updates (Sync fork on GitHub) without conflicts.
- **`my-build/`** is a clean implementation of the whole book in plain PyTorch. Its outputs match the book's reference code. See [`my-build/README.md`](my-build/README.md).

## Saving your progress

1. **Notebook work:** in Colab, File → *Save a copy in GitHub* → this repo, same path, branch `main`. Your edits, notes and outputs are committed to the fork. (*Save a copy in Drive* also works.)
2. **Where you are in the course:** tick stations off on the learning hub. Ticks and notes there sync to your Claude account.
3. **Trained models:** Colab wipes them when the session ends. Mount Google Drive and copy `checkpoints/` there; the last cell of `run_in_colab.ipynb` shows how.

## Tips

- From chapter 5 on, use a GPU: Runtime → Change runtime type → **T4 GPU** (free tier).
- In chapter 7, the optional Ollama evaluation section needs a local Ollama install, so skip it in Colab.
