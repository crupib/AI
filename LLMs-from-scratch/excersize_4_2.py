
import torch
import gc

from GPTModel import GPTModel

from GPT_CONFIGS import (
    GPT_CONFIG_SMALL,
    GPT_CONFIG_MEDIUM,
    GPT_CONFIG_LARGE,
    GPT_CONFIG_XL
)

configs = {
    "GPT-2 Small": GPT_CONFIG_SMALL,
    "GPT-2 Medium": GPT_CONFIG_MEDIUM,
    "GPT-2 Large": GPT_CONFIG_LARGE,
    "GPT-2 XL": GPT_CONFIG_XL
}

import subprocess

subprocess.run(["clear"])

for name, cfg in configs.items():

    torch.manual_seed(123)

    model = GPTModel(cfg)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print(f"\n{name}")
    print(f"Embedding dimension: {cfg['emb_dim']}")
    print(f"Transformer blocks: {cfg['n_layers']}")
    print(f"Attention heads: {cfg['n_heads']}")
    print(f"Total parameters: {total_params:,}")
    print(f"Parameters (millions): {total_params / 1e6:.2f}")

    # Release memory before creating the next model
    del model
    gc.collect()
