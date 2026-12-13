import torch
from torch import nn

relu = nn.ReLU()
t = torch.tensor([-2.0, -0.5, 0.0, 1.5, 3.0])
print(relu(t))      # negatives -> 0, the rest unchanged
