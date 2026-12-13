import torch
from torchvision import datasets
from torchvision.transforms import v2
from torchvision.utils import save_image

torch.manual_seed(1729)

training_data = datasets.FashionMNIST(
    root="data", train=True, download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
)
labels_map = {0: "T-Shirt", 1: "Trouser", 2: "Pullover", 3: "Dress", 4: "Coat",
              5: "Sandal", 6: "Shirt", 7: "Sneaker", 8: "Bag", 9: "Ankle Boot"}

pictures = []
for i in range(9):
    sample_idx = torch.randint(len(training_data), size=(1,)).item()
    img, label = training_data[sample_idx]
    print(f"{i + 1}. picture {sample_idx:>5}: {labels_map[label]}")
    pictures.append(img)

save_image(pictures, "samples.png", nrow=3, padding=2)
print("saved samples.png")
