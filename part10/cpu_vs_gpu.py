# The same training loop as Part 9 (official Quickstart), run on the device you pass:
#   uv run part10/cpu_vs_gpu.py cpu      or      uv run part10/cpu_vs_gpu.py cuda
import sys
import time

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

device = sys.argv[1]
torch.manual_seed(1729)

training_data = datasets.FashionMNIST(root="data", train=True, download=True, transform=ToTensor())
test_data = datasets.FashionMNIST(root="data", train=False, download=True, transform=ToTensor())
train_dataloader = DataLoader(training_data, batch_size=64)
test_dataloader = DataLoader(test_data, batch_size=64)

model = nn.Sequential(nn.Flatten(), nn.Linear(28*28, 512), nn.ReLU(),
                      nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10)).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)


def train():
    model.train()
    for X, y in train_dataloader:
        X, y = X.to(device), y.to(device)
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()


def test():
    model.eval()
    correct = 0
    with torch.no_grad():
        for X, y in test_dataloader:
            X, y = X.to(device), y.to(device)
            correct += (model(X).argmax(1) == y).sum().item()
    return 100 * correct / len(test_data)


start = time.perf_counter()
for epoch in range(1, 6):
    epoch_start = time.perf_counter()
    train()
    acc = test()
    print(f"[{device}] epoch {epoch}: accuracy {acc:.1f}%  ({time.perf_counter() - epoch_start:.1f} s)")
print(f"[{device}] 5 epochs: {time.perf_counter() - start:.1f} s")
