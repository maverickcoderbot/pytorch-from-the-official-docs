# A custom Dataset over picture files on disk (Part 7's pattern).
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor

from clothes import CLASSES


class ClothesDataset(Dataset):
    def __init__(self, folder):
        self.files = sorted(Path(folder).glob("*/*.png"))
        names = [c.replace("/", "_") for c in CLASSES]
        self.labels = [names.index(f.parent.name) for f in self.files]
        self.to_tensor = ToTensor()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        image = Image.open(self.files[i]).convert("L")
        return self.to_tensor(image), self.labels[i]
