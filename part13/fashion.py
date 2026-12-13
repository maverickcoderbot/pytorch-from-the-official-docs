# Shared pieces for Part 13: the official Quickstart model + data + loops
import torch
from torch import nn
from torchvision import datasets
from torchvision.transforms import ToTensor


class NeuralNetwork(nn.Module):       # same model as the official Quickstart
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.linear_relu_stack(self.flatten(x))


def get_data():
    train = datasets.FashionMNIST(root="data", train=True, download=True, transform=ToTensor())
    test = datasets.FashionMNIST(root="data", train=False, download=True, transform=ToTensor())
    return train, test


def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()
    total = 0.0
    for X, y in loader:
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total += loss.item() * len(X)
    return total / len(loader.dataset)          # average loss per picture


def evaluate(model, loader, loss_fn):
    model.eval()
    total, correct = 0.0, 0
    with torch.no_grad():
        for X, y in loader:
            pred = model(X)
            total += loss_fn(pred, y).item() * len(X)
            correct += (pred.argmax(1) == y).sum().item()
    n = len(loader.dataset)
    return total / n, correct / n               # (loss, accuracy)
