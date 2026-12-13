# model.train() vs model.eval(): some layers behave differently.
# Dropout randomly switches off values while training, and does nothing in eval mode.
import torch
from torch import nn

torch.manual_seed(1729)

layer = nn.Dropout(p=0.5)
x = torch.ones(8)

layer.train()
print("train mode:", layer(x))
layer.eval()
print("eval mode: ", layer(x))
