# Overfitting, on purpose: train on only 1,000 pictures and watch
# training accuracy race ahead of test accuracy (pictures it has never seen).
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import ToTensor

torch.manual_seed(1729)

training_data = datasets.FashionMNIST(root="data", train=True, download=True, transform=ToTensor())
test_data = datasets.FashionMNIST(root="data", train=False, download=True, transform=ToTensor())
small_train = Subset(training_data, range(1000))   # only the first 1,000 pictures

train_dataloader = DataLoader(small_train, batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=64)

model = nn.Sequential(nn.Flatten(), nn.Linear(28*28, 512), nn.ReLU(),
                      nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


def accuracy(dataloader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for X, y in dataloader:
            correct += (model(X).argmax(1) == y).sum().item()
    return 100 * correct / len(dataloader.dataset)


for epoch in range(1, 31):
    model.train()
    for X, y in train_dataloader:
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    if epoch in (1, 2, 5, 10, 20, 30):
        print(f"epoch {epoch:>2}: train {accuracy(train_dataloader):5.1f}%   test {accuracy(test_dataloader):5.1f}%")
