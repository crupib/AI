
import SA_class  # type: ignore[import-not-found]
import SA2_class  # type: ignore[import-not-found]
import torch  # type: ignore[import-not-found]

inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your    (x^1)
     [0.55, 0.87, 0.66],  # journey (x^2)
     [0.57, 0.85, 0.64],  # starts  (x^3)
     [0.22, 0.58, 0.33],  # with    (x^4)
     [0.77, 0.25, 0.10],  # one     (x^5)
     [0.05, 0.80, 0.55]]  # step    (x^6)
)

torch.manual_seed(789)

# Create both self-attention objects
sa_v2 = SA2_class.SelfAttention_v2(d_in=3, d_out=2)
sa_v1 = SA_class.SelfAttention_v1(d_in=3, d_out=2)

# Display outputs before copying weights
print("Before transferring weights:")

print("SelfAttention_v1:\n", sa_v1(inputs))
print("SelfAttention_v2:\n", sa_v2(inputs))

# Transfer the weights from v2 to v1
with torch.no_grad():
    sa_v1.W_query.copy_(sa_v2.W_query.weight.T)
    sa_v1.W_key.copy_(sa_v2.W_key.weight.T)
    sa_v1.W_value.copy_(sa_v2.W_value.weight.T)

# Calculate outputs after transferring weights
output_v1 = sa_v1(inputs)
output_v2 = sa_v2(inputs)

print("\nAfter transferring weights:")

print("SelfAttention_v1:\n", output_v1)
print("SelfAttention_v2:\n", output_v2)

# Verify that both outputs are equal
print("\nAre the outputs equal?",
      torch.allclose(output_v1, output_v2))

# Verify using an assertion
assert torch.allclose(output_v1, output_v2)

print("Exercise completed successfully!")
