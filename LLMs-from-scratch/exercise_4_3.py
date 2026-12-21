
import torch
import torch.nn as nn
import tiktoken
import subprocess

from GPTModel import GPTModel
from GPT_CONFIG_124M import GPT_CONFIG_124M

subprocess.run(["clear"])

# Copy the original configuration
cfg = GPT_CONFIG_124M.copy()

# Set different dropout probabilities
cfg["drop_rate_emb"] = 0.1
cfg["drop_rate_shortcut"] = 0.2
cfg["drop_rate_attn"] = 0.3

torch.manual_seed(123)

model = GPTModel(cfg)

print("GPT-2 Dropout Configuration")
print("-" * 40)

print(f"Embedding dropout: {model.drop_emb.p}")

print(
    f"Shortcut dropout: "
    f"{model.trf_blocks[0].drop_shortcut.p}"
)

print(
    f"Attention dropout: "
    f"{model.trf_blocks[0].att.dropout.p}"
)

# Tokenize input text
tokenizer = tiktoken.get_encoding("gpt2")

batch = torch.stack([
    torch.tensor(tokenizer.encode("Every effort moves you")),
    torch.tensor(tokenizer.encode("Every day holds a"))
])

# Run the model
model.train()

with torch.no_grad():
    out = model(batch)

print("\nInput shape:", batch.shape)
print("Output shape:", out.shape)

# Calculate total parameters
total_params = sum(
    p.numel() for p in model.parameters()
)

print(f"\nTotal parameters: {total_params:,}")
