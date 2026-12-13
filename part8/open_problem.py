import torch
from torch import nn

from common import NeuralNetwork, train_dataloader

torch.manual_seed(1729)
model = NeuralNetwork()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for batch, (X, y) in enumerate(train_dataloader):
    optimizer.zero_grad()
    loss = loss_fn(model(X), y)
    loss.backward()
    optimizer.step()
    if batch >= 290:
        print(f"step {batch + 1}: loss {loss.item():.3f}")
    if batch == 299:
        break

print("pictures seen:", 300 * 64, "of", len(train_dataloader.dataset))
