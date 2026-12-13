import torch
from torch import nn

picture = torch.arange(28 * 28).reshape(1, 1, 28, 28)   # pixel numbers 0..783
flat = nn.Flatten()(picture)

print("picture:", tuple(picture.shape), "-> flat:", tuple(flat.shape))
print("pixel (row 5, col 10) is at flat position", (flat[0] == picture[0, 0, 5, 10]).nonzero().item())
print("the pixel right below it is at position  ", (flat[0] == picture[0, 0, 6, 10]).nonzero().item())
