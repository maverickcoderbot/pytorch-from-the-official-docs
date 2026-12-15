# clothes: a clothes classifier you trained yourself

Part 17 (capstone) of "PyTorch from the Official Docs". Python 3.15.2, torch 2.15.0 (CUDA 13.2 build),
torchvision 0.29.2, pydantic 2.14.4, tensorboard 2.22.0 (exact versions in uv.lock).

```bash
uv sync --locked
uv run clothes-prepare              # FashionMNIST -> data/clothes/{train,test}/<class>/*.png
uv run clothes-train --epochs 3     # settings: clothes.toml (checked by pydantic)
uv run clothes-train --resume       # carry on from checkpoints/last.pt to epochs = 8
uv run tensorboard --logdir runs    # the training curves
uv run clothes-eval                 # test accuracy, per class, most common mistake -> artifacts/report.json
uv run clothes-export               # artifacts/clothes.pt2 (torch.export: runs without ClothesNet)
uv run clothes-predict picture.png  # top 3 guesses (--top-k 1..10)
```

Training uses the GPU (`device = "cuda"` in clothes.toml). No NVIDIA GPU? Set `device = "cpu"` and `amp = false`.
The model only knows the 10 FashionMNIST classes and expects a light piece of clothing on a black background.
