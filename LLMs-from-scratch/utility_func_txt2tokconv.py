
from matplotlib.pylab import rint
import tiktoken
import torch

import gpt_gen_text

from pkg.llms_from_scratch.ch04 import generate_text_simple


def text_to_token_ids(text, tokenizer):

    encoded = tokenizer.encode(
        text,
        allowed_special={'<|endoftext|>'}
    )

    encoded_tensor = torch.tensor(encoded).unsqueeze(0)

    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):

    flat = token_ids.squeeze(0)

    return tokenizer.decode(flat.tolist())
inputs = torch.tensor([[16833,3626,6100], [40,1107,588]])
targets = torch.tensor([[3626,6100,345], [1107,588,11311]])

# Starting text
start_context = "Every effort moves you"

# Initialize tokenizer
tokenizer = tiktoken.get_encoding("gpt2")

# Generate text using our GPT model
token_ids = generate_text_simple(
    model=gpt_gen_text.model,
    idx=text_to_token_ids(start_context, tokenizer),
    max_new_tokens=10,
    context_size=gpt_gen_text.GPT_CONFIG_124M["context_length"]
)

print("\nInput text:")
print(start_context)

print("\nToken IDs:")
print(token_ids)

print("\nToken IDs shape:")
print(token_ids.shape)

print("\nOutput text:")
print(token_ids_to_text(token_ids, tokenizer))
with torch.no_grad():
    logits = gpt_gen_text.model(inputs)
probas = torch.softmax(logits, dim=-1)
print("Inputs shape:", inputs.shape)
print("Logits shape:", logits.shape)
print("Probas shape:", probas.shape)
token_ids = torch.argmax(probas, dim=-1, keepdim=True)
print("Token IDS:", token_ids)
print(f"Targets batch 1: {token_ids_to_text(targets[0], tokenizer)}")
print(f"Outputs batch 1:"
      f" {token_ids_to_text(token_ids[0].flatten(), tokenizer)}")
print("***************************************")
loss = torch.nn.functional.cross_entropy(
    logits.flatten(0, 1),
    targets.flatten()
)

print("Loss:", loss.item())