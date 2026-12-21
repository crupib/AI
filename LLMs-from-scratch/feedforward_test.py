
import torch
from torch import nn
from ExampleDeepNeuralNetwork import ExampleDeepNeuralNetwork
from FeedForward import FeedForward

from DummyGPTModel import DummyGPTModel
from GPT_CONFIG_124M import GPT_CONFIG_124M
from LayerNorm import LayerNorm

def print_gradients(model, x):
    output = model(x)             #1
    target = torch.tensor([[0.]])

    loss = nn.MSELoss()
    loss = loss(output, target)    #2

    loss.backward()          #3

    for name, param in model.named_parameters():
        if 'weight' in name:
            print(f"{name} has gradient mean of {param.grad.abs().mean().item()}")
            

print("*********shortcut ***********************************************")
layer_sizes = [3, 3, 3, 3, 3, 1]  
sample_input = torch.tensor([[1., 0., -1.]])
torch.manual_seed(123)                            #1
model_without_shortcut = ExampleDeepNeuralNetwork(
    layer_sizes, use_shortcut=False
)
print("*********withoutshortcut ***********************************************")
print_gradients(model_without_shortcut, sample_input)
torch.manual_seed(123) 
model_with_shortcut = ExampleDeepNeuralNetwork(
    layer_sizes, use_shortcut=True
)

print("*********with shortcut ***********************************************")
print_gradients(model_with_shortcut, sample_input)