import torch

torch.manual_seed(1729)
t = torch.rand(3, 4)

print("shape: ", t.shape)
print("ndim:  ", t.ndim)
print("dtype: ", t.dtype)
print("device:", t.device)

# A different number type, chosen on purpose
small = torch.ones(2, 3, dtype=torch.int16)
print(small)
print(small.dtype)

# 0, 1, 2 and 3 dimensions
print(torch.tensor(7).shape)
print(torch.tensor([1, 2, 3]).shape)
print(torch.zeros(2, 3).shape)
print(torch.zeros(4, 2, 3).shape)
