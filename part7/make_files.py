import csv
from pathlib import Path

from torchvision import datasets

# Write 12 test pictures to disk as PNG files + a labels.csv,
# like a folder of your own photos would look.
raw = datasets.FashionMNIST(root="data", train=False, download=True)
folder = Path("data/my_clothes")
folder.mkdir(parents=True, exist_ok=True)

with open(folder / "labels.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["file", "label"])
    for i in range(12):
        img, label = raw[i]
        name = f"item{i:02}.png"
        img.save(folder / name)
        writer.writerow([name, label])

print(sorted(p.name for p in folder.iterdir()))
print(open(folder / "labels.csv").read())
