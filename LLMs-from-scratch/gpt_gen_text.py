
import torch
from GPTModel import GPTModel

GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 256,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,

    # Separate dropout parameters from Exercise 4.3
    "drop_rate_emb": 0.1,
    "drop_rate_shortcut": 0.1,
    "drop_rate_attn": 0.1,

    "qkv_bias": False
}

torch.manual_seed(123)

model = GPTModel(GPT_CONFIG_124M)

model.eval()

print("GPT model initialized successfully!")

#print(f"Embedding dropout: {model.drop_emb.p}")
#print(f"Shortcut dropout: {model.trf_blocks[0].drop_shortcut.p}")
#print(f"Attention dropout: {model.trf_blocks[0].att.dropout.p}")

#total_params = sum(p.numel() for p in model.parameters())

#print(f"Total parameters: {total_params:,}")
