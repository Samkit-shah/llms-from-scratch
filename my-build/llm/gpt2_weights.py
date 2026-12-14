"""Chapter 5.5 - Loading OpenAI's pretrained GPT-2 weights into our GPTModel.

Uses the safetensors files on the Hugging Face Hub (the book's
ch05/02_alternative_weight_loading route), which avoids a TensorFlow
dependency. OpenAI stored Q/K/V as one fused `c_attn` matrix in Conv1D
layout, so we split it in three and transpose.
"""
from pathlib import Path

import torch

from .model import GPT2_SIZES, GPTModel

HF_REPO = {
    "gpt2-small (124M)": "gpt2",
    "gpt2-medium (355M)": "gpt2-medium",
    "gpt2-large (774M)": "gpt2-large",
    "gpt2-xl (1558M)": "gpt2-xl",
}


def gpt2_config(model_name="gpt2-small (124M)", context_length=1024, drop_rate=0.0):
    cfg = {"vocab_size": 50257, "context_length": context_length,
           "drop_rate": drop_rate, "qkv_bias": True}  # OpenAI used biases in Q/K/V
    cfg.update(GPT2_SIZES[model_name])
    return cfg


def download_gpt2(model_name="gpt2-small (124M)", models_dir="gpt2"):
    import requests

    repo = HF_REPO[model_name]
    path = Path(models_dir) / f"model-{repo}.safetensors"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/openai-community/{repo}/resolve/main/model.safetensors"
    print(f"Downloading {url}")
    tmp = path.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.rename(path)
    return path


def _assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(right.detach().clone())


def load_weights_into_gpt(gpt, params):
    gpt.pos_emb.weight = _assign(gpt.pos_emb.weight, params["wpe.weight"])
    gpt.tok_emb.weight = _assign(gpt.tok_emb.weight, params["wte.weight"])

    for b, block in enumerate(gpt.trf_blocks):
        p = lambda name: params[f"h.{b}.{name}"]  # noqa: E731
        att, ff = block.att, block.ff

        q_w, k_w, v_w = torch.chunk(p("attn.c_attn.weight"), 3, dim=-1)
        q_b, k_b, v_b = torch.chunk(p("attn.c_attn.bias"), 3, dim=-1)
        att.W_query.weight = _assign(att.W_query.weight, q_w.T)
        att.W_key.weight = _assign(att.W_key.weight, k_w.T)
        att.W_value.weight = _assign(att.W_value.weight, v_w.T)
        att.W_query.bias = _assign(att.W_query.bias, q_b)
        att.W_key.bias = _assign(att.W_key.bias, k_b)
        att.W_value.bias = _assign(att.W_value.bias, v_b)
        att.out_proj.weight = _assign(att.out_proj.weight, p("attn.c_proj.weight").T)
        att.out_proj.bias = _assign(att.out_proj.bias, p("attn.c_proj.bias"))

        ff.layers[0].weight = _assign(ff.layers[0].weight, p("mlp.c_fc.weight").T)
        ff.layers[0].bias = _assign(ff.layers[0].bias, p("mlp.c_fc.bias"))
        ff.layers[2].weight = _assign(ff.layers[2].weight, p("mlp.c_proj.weight").T)
        ff.layers[2].bias = _assign(ff.layers[2].bias, p("mlp.c_proj.bias"))

        block.norm1.scale = _assign(block.norm1.scale, p("ln_1.weight"))
        block.norm1.shift = _assign(block.norm1.shift, p("ln_1.bias"))
        block.norm2.scale = _assign(block.norm2.scale, p("ln_2.weight"))
        block.norm2.shift = _assign(block.norm2.shift, p("ln_2.bias"))

    gpt.final_norm.scale = _assign(gpt.final_norm.scale, params["ln_f.weight"])
    gpt.final_norm.shift = _assign(gpt.final_norm.shift, params["ln_f.bias"])
    # GPT-2 ties the output head to the token embedding ("weight tying")
    gpt.out_head.weight = _assign(gpt.out_head.weight, params["wte.weight"])


def load_pretrained_gpt2(model_name="gpt2-small (124M)", models_dir="gpt2", drop_rate=0.0):
    from safetensors.torch import load_file

    cfg = gpt2_config(model_name, drop_rate=drop_rate)
    model = GPTModel(cfg)
    load_weights_into_gpt(model, load_file(str(download_gpt2(model_name, models_dir))))
    model.eval()
    return model, cfg
