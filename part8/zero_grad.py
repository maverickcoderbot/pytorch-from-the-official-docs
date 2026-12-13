import torch
from torch import nn

from common import NeuralNetwork, train_dataloader

torch.manual_seed(1729)
model = NeuralNetwork()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
knob = model.linear_relu_stack[4].bias

X, y = next(iter(train_dataloader))
for i in range(3):                       # same batch, NO zero_grad
    loss_fn(model(X), y).backward()
    print(f"after backward {i + 1}:", knob.grad[:3])

optimizer.zero_grad()
print("after zero_grad:", knob.grad)
