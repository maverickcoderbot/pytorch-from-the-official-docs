import torch
from torch import nn

from common import NeuralNetwork, train_dataloader

loss_fn = nn.CrossEntropyLoss()

for name, make_optimizer in [
    ("SGD  lr=1e-3", lambda p: torch.optim.SGD(p, lr=1e-3)),
    ("SGD  lr=0.1 ", lambda p: torch.optim.SGD(p, lr=0.1)),
    ("Adam lr=1e-3", lambda p: torch.optim.Adam(p, lr=1e-3)),
    ("Adam lr=0.1 ", lambda p: torch.optim.Adam(p, lr=0.1)),
]:
    torch.manual_seed(1729)                  # same start, same batches
    model = NeuralNetwork()
    optimizer = make_optimizer(model.parameters())
    losses = []
    for batch, (X, y) in enumerate(train_dataloader):
        optimizer.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if batch == 299:
            break
    print(name, end="  ")
    for start in range(0, 300, 50):
        print(f"{sum(losses[start:start + 50]) / 50:.3f}", end=" ")
    print()
