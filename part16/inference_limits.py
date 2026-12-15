import torch

w = torch.tensor([2.0], requires_grad=True)

with torch.no_grad():
    a = torch.tensor([3.0])
with torch.inference_mode():
    b = torch.tensor([3.0])

print((w * a).requires_grad)         # made under no_grad: fine for training later
try:
    (w * b).sum().backward()         # made under inference_mode: not allowed
except RuntimeError as err:
    print("error:", err)
