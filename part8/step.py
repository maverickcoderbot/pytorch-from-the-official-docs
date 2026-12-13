import torch
from torch import nn

from common import NeuralNetwork, train_dataloader

torch.manual_seed(1729)
model = NeuralNetwork()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

X, y = next(iter(train_dataloader))
knob = model.linear_relu_stack[4].bias          # 10 of the model's knobs

loss = loss_fn(model(X), y)
print("loss before:", loss.item())
print("knobs before:", knob.data[:4])

optimizer.zero_grad()    # 1. clear old gradients
loss.backward()          # 2. work out new ones
optimizer.step()         # 3. turn every knob a little

print("gradient:    ", knob.grad[:4])
print("knobs after: ", knob.data[:4])
print("loss after:  ", loss_fn(model(X), y).item())
