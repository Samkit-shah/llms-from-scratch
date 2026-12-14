"""Chapter 3 - Coding attention mechanisms.

Builds up from simplified self-attention to the causal multi-head attention
module used inside every GPT transformer block.
"""
import torch
import torch.nn as nn


def simple_self_attention(inputs):
    """Section 3.3: attention with no trainable weights.

    Each token's context vector is a softmax-weighted average of all inputs,
    weighted by dot-product similarity.
    """
    attn_scores = inputs @ inputs.T
    attn_weights = torch.softmax(attn_scores, dim=-1)
    return attn_weights @ inputs


class SelfAttentionV2(nn.Module):
    """Section 3.4: scaled dot-product attention with trainable Q/K/V."""

    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        q, k, v = self.W_query(x), self.W_key(x), self.W_value(x)
        attn_scores = q @ k.T
        attn_weights = torch.softmax(attn_scores / k.shape[-1] ** 0.5, dim=-1)
        return attn_weights @ v


class MultiHeadAttention(nn.Module):
    """Section 3.6: causal multi-head attention with weight splits.

    One large Q/K/V projection is reshaped into `num_heads` heads, so all heads
    are computed in a single batched matmul. A causal mask stops each token
    from attending to tokens after it, and dropout is applied to the weights.
    """

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # combines head outputs
        self.dropout = nn.Dropout(dropout)
        # Buffer: moves with the module to GPU/CPU but is not a trained parameter
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, _ = x.shape

        # (b, T, d_out) -> (b, T, heads, head_dim) -> (b, heads, T, head_dim)
        def split_heads(t):
            return t.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        queries = split_heads(self.W_query(x))
        keys = split_heads(self.W_key(x))
        values = split_heads(self.W_value(x))

        attn_scores = queries @ keys.transpose(2, 3)  # (b, heads, T, T)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # (b, heads, T, head_dim) -> (b, T, heads, head_dim) -> (b, T, d_out)
        context = (attn_weights @ values).transpose(1, 2)
        context = context.contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context)
