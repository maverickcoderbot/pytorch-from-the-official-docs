# model.pth without the class code: what's really in the file?
import torch

loaded = torch.load("model.pth", weights_only=True)
print(type(loaded).__name__)
for name, knobs in loaded.items():
    print(f"  {name:28s} {tuple(knobs.shape)}")

picture = torch.rand(1, 1, 28, 28)
try:
    loaded(picture)
except TypeError as err:
    print("TypeError:", err)
