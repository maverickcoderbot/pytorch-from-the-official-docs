import torch
from torch import nn

from common import NeuralNetwork, train_dataloader

loss_fn = nn.CrossEntropyLoss()

for lr, use_zero_grad in [(1e-3, True), (1e-3, False), (0.1, True), (0.1, False)]:
    torch.manual_seed(1729)                  # same start, same batches
    model = NeuralNetwork()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    losses = []
    for batch, (X, y) in enumerate(train_dataloader):
        if use_zero_grad:
            optimizer.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if batch == 299:
            break
    print(f"lr={lr:<5} zero_grad={use_zero_grad!s:5}", end=" ")
    for start in range(0, 300, 50):
        print(f"{sum(losses[start:start + 50]) / 50:.3f}", end=" ")
    print()
