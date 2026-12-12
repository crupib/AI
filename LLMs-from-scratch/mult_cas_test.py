from combo_multi_head_causual import MultiHeadAttention
import torch

inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your
     [0.55, 0.87, 0.66],  # journey
     [0.57, 0.85, 0.64],  # starts
     [0.22, 0.58, 0.33],  # with
     [0.77, 0.25, 0.10],  # one
     [0.05, 0.80, 0.55]]  # step
)

torch.manual_seed(123)

batch = torch.stack((inputs, inputs), dim=0)

batch_size, context_length, d_in = batch.shape

d_out = 2

mha = MultiHeadAttention(
    d_in,
    d_out,
    context_length,
    0.0,
    num_heads=2
)

context_vecs = mha(batch)

print("Input shape:", inputs.shape)
print("Batch shape:", batch.shape)
print("Number of heads:", mha.num_heads)
print("Head dimension:", mha.head_dim)
print("Context vectors:\n", context_vecs)
print("context_vecs.shape:", context_vecs.shape)