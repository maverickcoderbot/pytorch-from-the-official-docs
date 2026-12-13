import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

torch.manual_seed(1729)

training_data = datasets.FashionMNIST(
    root="data", train=True, download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
)
train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)

print("batches per pass:", len(train_dataloader))

train_features, train_labels = next(iter(train_dataloader))
print(f"Feature batch shape: {train_features.size()}")
print(f"Labels batch shape: {train_labels.size()}")
print("first 10 labels:", train_labels[:10])

# shuffle=True: a new pass gives a different order
train_features, train_labels = next(iter(train_dataloader))
print("next pass, first 10:", train_labels[:10])

# the last batch gets what is left over
*_, (last_features, last_labels) = train_dataloader
print("last batch shape:", last_features.size())
