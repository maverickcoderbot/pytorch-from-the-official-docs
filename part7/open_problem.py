import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

torch.manual_seed(1729)

test_data = datasets.FashionMNIST(
    root="data", train=False, download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
)
test_dataloader = DataLoader(test_data, batch_size=64)


class NeuralNetwork(nn.Module):          # the model from Part 6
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
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits


model = NeuralNetwork()

X, y = next(iter(test_dataloader))
guesses = model(X).argmax(1)
print("guesses:", guesses[:10])
print("answers:", y[:10])
print("right in this batch:", (guesses == y).sum().item(), "of", len(y))

correct = 0
with torch.no_grad():
    for X, y in test_dataloader:
        correct += (model(X).argmax(1) == y).sum().item()
print(f"right on all test pictures: {correct} of {len(test_data)} = {100 * correct / len(test_data):.1f}%")
