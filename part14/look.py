# The official ants-vs-bees data, and the pretrained ResNet18 we borrow.
import os

from torchvision import datasets, models

data_dir = "data/hymenoptera_data"
for split in ["train", "val"]:
    ds = datasets.ImageFolder(os.path.join(data_dir, split))
    counts = {name: ds.targets.count(i) for i, name in enumerate(ds.classes)}
    print(f"{split}: {len(ds)} pictures {counts}")

model = models.resnet18(weights="IMAGENET1K_V1")
print(f"ResNet18: {sum(p.numel() for p in model.parameters()):,} weights, "
      f"trained on ImageNet ({len(models.ResNet18_Weights.IMAGENET1K_V1.meta['categories'])} categories)")
print("last layer:", model.fc)
