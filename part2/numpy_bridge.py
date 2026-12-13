import numpy as np
import torch

# Tensor -> NumPy: same memory
t = torch.ones(5)
n = t.numpy()
t.add_(1)          # change the tensor...
print("t:", t)
print("n:", n)     # ...and the array changed too

# NumPy -> tensor: same memory again
a = np.zeros(3)
shared = torch.from_numpy(a)
copied = torch.tensor(a)
a[0] = 99
print("shared:", shared)
print("copied:", copied)
