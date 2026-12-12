import CausalAttention
import torch

inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your
     [0.55, 0.87, 0.66],  # journey
     [0.57, 0.85, 0.64],  # starts
     [0.22, 0.58, 0.33],  # with
     [0.77, 0.25, 0.10],  # one
     [0.05, 0.80, 0.55]]  # step
)

# Create two batches
batch = torch.stack((inputs, inputs), dim=0)

d_in = inputs.shape[1]
d_out = 2

torch.manual_seed(123)

context_length = batch.shape[1]

ca = CausalAttention.CausalAttention(
    d_in,
    d_out,
    context_length,
    0.0
)

context_vecs = ca(batch)

print("Input shape:", inputs.shape)
print("Batch shape:", batch.shape)
print("Context vector shape:", context_vecs.shape)
print("Context vectors:\n", context_vecs)