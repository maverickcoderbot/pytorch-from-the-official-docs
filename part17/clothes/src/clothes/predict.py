# clothes-predict picture.png [--top-k N]
import argparse

import torch
from PIL import Image
from pydantic import ValidationError
from torchvision.transforms import ToTensor

from clothes import CLASSES
from clothes.config import load


def main():
    parser = argparse.ArgumentParser(description="What piece of clothing is in this picture?")
    parser.add_argument("image")
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args()
    try:
        cfg = load("predict", top_k=args.top_k)
    except ValidationError as e:
        raise SystemExit(f"bad setting:\n{e}")

    model = torch.export.load(cfg.model_path).module()      # no ClothesNet import needed
    image = Image.open(args.image).convert("L").resize((28, 28))
    x = ToTensor()(image).unsqueeze(0)
    with torch.inference_mode():
        probs = model(x).softmax(1)[0]
    top = probs.topk(cfg.top_k)
    for p, i in zip(top.values, top.indices):
        print(f"{CLASSES[i]:<12} {100 * p:5.1f}%")
