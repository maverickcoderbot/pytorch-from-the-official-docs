# The report card: test accuracy, per class, and the most common mix-up.
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from clothes import CLASSES
from clothes.data import ClothesDataset
from clothes.model import ClothesNet


def main():
    model = ClothesNet()
    model.load_state_dict(torch.load("checkpoints/last.pt", weights_only=True)["model"])
    model.eval()
    test_set = ClothesDataset("data/clothes/test")
    confusion = torch.zeros(10, 10, dtype=torch.long)       # rows: real class, columns: guess
    with torch.no_grad():
        for X, y in DataLoader(test_set, batch_size=512, num_workers=4):
            for real, guess in zip(y, model(X).argmax(1)):
                confusion[real, guess] += 1

    per_class = (100 * confusion.diag() / confusion.sum(1)).tolist()
    overall = 100 * confusion.diag().sum().item() / len(test_set)
    print(f"test accuracy: {overall:.1f}% on {len(test_set):,} pictures it never trained on")
    for name, acc in sorted(zip(CLASSES, per_class), key=lambda p: p[1]):
        print(f"  {name:<12} {acc:5.1f}%")
    off = confusion.clone()
    off.fill_diagonal_(0)
    real, guess = divmod(off.argmax().item(), 10)
    print(f"most common mistake: {CLASSES[real]} -> {CLASSES[guess]} ({off[real, guess].item()} times)")

    Path("artifacts").mkdir(exist_ok=True)
    report = {"test_accuracy": round(overall, 2),
              "per_class": {n: round(a, 2) for n, a in zip(CLASSES, per_class)},
              "confusion": confusion.tolist()}
    Path("artifacts/report.json").write_text(json.dumps(report, indent=2))
    print("saved artifacts/report.json")
