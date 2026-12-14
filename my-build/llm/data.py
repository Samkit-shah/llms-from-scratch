"""Chapter 2 - Working with text data.

Covers: a toy regex tokenizer (to show how tokenization works), the GPT-2
byte-pair-encoding tokenizer via tiktoken, and a sliding-window dataset that
turns a long text into (input, next-token target) pairs.
"""
import re
from pathlib import Path

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset


class SimpleTokenizerV2:
    """Word-level tokenizer from section 2.4, with <|unk|> and <|endoftext|>.

    Kept for teaching purposes; the real model uses GPT-2's BPE tokenizer,
    which never needs an unknown token because it can fall back to bytes.
    """

    SPLIT = r'([,.:;?_!"()\']|--|\s)'

    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    @classmethod
    def from_text(cls, text):
        tokens = [t.strip() for t in re.split(cls.SPLIT, text) if t.strip()]
        words = sorted(set(tokens)) + ["<|endoftext|>", "<|unk|>"]
        return cls({w: i for i, w in enumerate(words)})

    def encode(self, text):
        tokens = [t.strip() for t in re.split(self.SPLIT, text) if t.strip()]
        tokens = [t if t in self.str_to_int else "<|unk|>" for t in tokens]
        return [self.str_to_int[t] for t in tokens]

    def decode(self, ids):
        text = " ".join(self.int_to_str[i] for i in ids)
        return re.sub(r'\s+([,.?!"()\'])', r"\1", text)


_LOCAL_VOCAB = Path(__file__).resolve().parent.parent / "data" / "gpt2_tokenizer"
_tokenizer = None


def get_tokenizer():
    """GPT-2's BPE tokenizer (50,257 tokens).

    Loads OpenAI's original vocab.bpe / encoder.json from data/gpt2_tokenizer
    (shipped in the book's repo), so it works offline. The files are checked
    against the same SHA-256 hashes tiktoken uses for its download.
    """
    global _tokenizer
    if _tokenizer is None:
        from tiktoken.load import data_gym_to_mergeable_bpe_ranks

        ranks = data_gym_to_mergeable_bpe_ranks(
            vocab_bpe_file=str(_LOCAL_VOCAB / "vocab.bpe"),
            encoder_json_file=str(_LOCAL_VOCAB / "encoder.json"),
            vocab_bpe_hash="1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
            encoder_json_hash="196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
        )
        from tiktoken_ext.openai_public import r50k_pat_str
        _tokenizer = tiktoken.Encoding(
            name="gpt2", explicit_n_vocab=50257, pat_str=r50k_pat_str,
            mergeable_ranks=ranks, special_tokens={"<|endoftext|>": 50256},
        )
    return _tokenizer


class GPTDatasetV1(Dataset):
    """Sliding window over token IDs: target is the input shifted by one."""

    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids, self.target_ids = [], []
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
        assert len(token_ids) > max_length, "Text is shorter than max_length"
        for i in range(0, len(token_ids) - max_length, stride):
            self.input_ids.append(torch.tensor(token_ids[i:i + max_length]))
            self.target_ids.append(torch.tensor(token_ids[i + 1:i + max_length + 1]))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(txt, batch_size=4, max_length=256, stride=128,
                         shuffle=True, drop_last=True, num_workers=0):
    dataset = GPTDatasetV1(txt, get_tokenizer(), max_length, stride)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, num_workers=num_workers)
