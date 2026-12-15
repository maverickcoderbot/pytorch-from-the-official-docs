# Turn the official FashionMNIST download into ordinary picture files:
#   data/clothes/train/Sneaker/00042.png ...
from pathlib import Path

from torchvision import datasets

from clothes import CLASSES


def main():
    out = Path("data/clothes")
    for split, train in [("train", True), ("test", False)]:
        ds = datasets.FashionMNIST(root="data", train=train, download=True)
        for i, (image, label) in enumerate(ds):
            folder = out / split / CLASSES[label].replace("/", "_")
            folder.mkdir(parents=True, exist_ok=True)
            image.save(folder / f"{i:05d}.png")
        print(f"{split}: {len(ds)} pictures -> {out / split}")
