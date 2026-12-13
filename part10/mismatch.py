import torch
from torch import nn

torch.manual_seed(1729)
model = nn.Linear(784, 10).to("cuda")   # the model moved to the GPU...
X = torch.rand(64, 784)                 # ...but the data was made on the CPU

print("model on:", next(model.parameters()).device, "| data on:", X.device)
try:
    model(X)
except RuntimeError as e:
    print("RuntimeError:", e)

X = X.to("cuda")                        # the fix: move the data too
print("after X.to('cuda'):", model(X).shape, model(X).device)
