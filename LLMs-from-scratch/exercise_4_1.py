
import torch

from FeedForward import FeedForward
from combo_multi_head_causual import MultiHeadAttention
from GPT_CONFIG_124M import GPT_CONFIG_124M

import subprocess

subprocess.run(["clear"])

cfg = GPT_CONFIG_124M

# Create feed-forward module
ff = FeedForward(cfg)

# Create multi-head attention module
mha = MultiHeadAttention(
    d_in=cfg["emb_dim"],
    d_out=cfg["emb_dim"],
    context_length=cfg["context_length"],
    dropout=cfg["drop_rate"],
    num_heads=cfg["n_heads"],
    qkv_bias=cfg["qkv_bias"]
)

# Count trainable parameters
ff_params = sum(
    p.numel() for p in ff.parameters()
    if p.requires_grad
)

mha_params = sum(
    p.numel() for p in mha.parameters()
    if p.requires_grad
)

print(f"FeedForward parameters: {ff_params:,}")
print(f"MultiHeadAttention parameters: {mha_params:,}")
print(f"Combined parameters: {ff_params + mha_params:,}")
print(f"Ratio: {ff_params / mha_params:.4f}")

print("***************************************************\n")

print("\nFeedForward details:")

for name, param in ff.named_parameters():
    print(name, param.shape, f"{param.numel():,}")

print("\nMultiHeadAttention details:")

for name, param in mha.named_parameters():
    print(name, param.shape, f"{param.numel():,}")