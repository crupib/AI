
import tiktoken
import torch
from torch import nn

from DummyGPTModel import DummyGPTModel
from GPT_CONFIG_124M import GPT_CONFIG_124M
from LayerNorm import LayerNorm
tokenizer = tiktoken.get_encoding("gpt2")

batch = []

txt1 = "Every effort moves you"
txt2 = "Every day holds a"

batch.append(torch.tensor(tokenizer.encode(txt1)))
batch.append(torch.tensor(tokenizer.encode(txt2)))

batch = torch.stack(batch, dim=0)

print("Input batch:")
print(batch)

torch.manual_seed(123)

model = DummyGPTModel(GPT_CONFIG_124M)

logits = model(batch)

print("Output logits shape:", logits.shape)
print("Output logits:", logits)
print("********************************************************")
torch.manual_seed(123)
batch_example = torch.randn(2, 5)     #1
layer = nn.Sequential(nn.Linear(5, 6), nn.ReLU())
out = layer(batch_example)
print(out) 
print("********************************************************")
torch.manual_seed(123)    
mean = out.mean(dim=-1, keepdim=True)
var = out.var(dim=-1, keepdim=True)
print("Mean:\n", mean)
print("Variance:\n", var)
#print("********************************************************")
#torch.manual_seed(123)    
#mean = out.mean(dim=-1, keepdim=False)
#var = out.var(dim=-1, keepdim=False)
#print("Variance:\n", var)
print("********************************************************")
out_norm = (out - mean) / torch.sqrt(var)
mean = out_norm.mean(dim=-1, keepdim=True)
var = out_norm.var(dim=-1, keepdim=True)
print("Normalized layer outputs:\n", out_norm)
torch.set_printoptions(sci_mode=False)
print("Mean:\n", mean)
print("Variance:\n", var)
print("*********LayerNorm***********************************************")
ln = LayerNorm(emb_dim=5)
out_ln = ln(batch_example)
mean = out_ln.mean(dim=-1, keepdim=True)
var = out_ln.var(dim=-1, unbiased=False, keepdim=True)
print("Mean:\n", mean)
print("Variance:\n", var)