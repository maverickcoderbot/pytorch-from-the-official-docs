import torch

torch.manual_seed(1729)  # same seed = same "random" numbers
x = torch.rand(5, 3)
print(x)
print("torch version:", torch.__version__)
