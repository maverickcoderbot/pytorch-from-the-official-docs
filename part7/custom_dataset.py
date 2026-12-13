import csv
import os

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.io import decode_image
from torchvision.transforms import v2


class CustomImageDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        with open(annotations_file, newline="") as f:
            rows = list(csv.reader(f))[1:]          # skip the header line
        self.img_labels = [(name, int(label)) for name, label in rows]
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        name, label = self.img_labels[idx]
        image = decode_image(os.path.join(self.img_dir, name))
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        return image, label


my_data = CustomImageDataset(
    "data/my_clothes/labels.csv", "data/my_clothes",
    transform=v2.ToDtype(torch.float32, scale=True),
)
print("len:", len(my_data))
img, label = my_data[0]
print("item 0:", img.shape, img.dtype, "label", label)

loader = DataLoader(my_data, batch_size=4)
for features, labels in loader:
    print(features.shape, labels)
