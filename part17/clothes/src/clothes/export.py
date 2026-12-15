# Export the trained model to one file that runs WITHOUT this project's model code (Part 16).
import torch

from clothes.model import ClothesNet


def main():
    model = ClothesNet()
    model.load_state_dict(torch.load("checkpoints/last.pt", weights_only=True)["model"])
    model.eval()
    example = (torch.rand(1, 1, 28, 28),)
    exported = torch.export.export(model, example)
    torch.export.save(exported, "artifacts/clothes.pt2")
    print("saved artifacts/clothes.pt2")
