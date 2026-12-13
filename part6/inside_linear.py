import torch
from torch import nn

torch.manual_seed(1729)

layer = nn.Linear(3, 2)       # 3 numbers in, 2 numbers out
print(layer.weight)           # shape (2, 3): one row per output
print(layer.bias)             # one extra number per output

x = torch.tensor([[1., 2., 3.]])
print(layer(x))
print(x @ layer.weight.T + layer.bias)   # the same, by hand (Part 3's @)
