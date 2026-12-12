from combo_multi_head_causual import MultiHeadAttention
import torch

torch.manual_seed(123)

# GPT-2 Small configuration
batch_size = 2
context_length = 1024
d_in = 768
d_out = 768
num_heads = 12
dropout = 0.0

# Generate simulated input embeddings
inputs = torch.randn(context_length, d_in)

# Create a batch of two identical inputs
batch = torch.stack((inputs, inputs), dim=0)

# Initialize GPT-2 sized multi-head attention
mha = MultiHeadAttention(
    d_in=d_in,
    d_out=d_out,
    context_length=context_length,
    dropout=dropout,
    num_heads=num_heads,
    qkv_bias=True
)

# Disable training mode
mha.eval()

# Calculate context vectors
with torch.no_grad():
    context_vecs = mha(batch)

print("Input shape:", inputs.shape)
print("Batch shape:", batch.shape)
print("Number of heads:", mha.num_heads)
print("Head dimension:", mha.head_dim)
print("Context length:", context_length)

# Display a small sample of the context vectors
print("Context vectors (sample):\n", context_vecs[0, :3, :5])

print("context_vecs.shape:", context_vecs.shape)

# Count trainable parameters
total_params = sum(p.numel() for p in mha.parameters())

print("Total parameters:", f"{total_params:,}")