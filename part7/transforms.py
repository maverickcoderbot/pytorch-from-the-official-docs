import torch
import torch.nn.functional as F
from torchvision import datasets
from torchvision.transforms import v2

# 1. No transform: what the dataset gives you by itself
raw = datasets.FashionMNIST(root="data", train=True, download=True)
img, label = raw[0]
print("no transform:", type(img), img.size, "label", label)
print("middle pixel:", img.getpixel((14, 14)))

# 2. transform: picture -> tensor of numbers from 0 to 1
ds = datasets.FashionMNIST(
    root="data", train=True, download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
    target_transform=v2.Lambda(
        lambda y: F.one_hot(torch.tensor(y), num_classes=10).float()
    ),
)
img, label = ds[0]
print("transform:   ", type(img), img.shape, img.dtype)
print("is a tensor: ", isinstance(img, torch.Tensor))
print("middle pixel:", img[0, 14, 14])
print("smallest, biggest:", img.min(), img.max())

# 3. target_transform: label 9 -> ten slots, a 1 in slot 9
print("label:", label)
