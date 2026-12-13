import torch

a = torch.tensor([[1., 2., 3.],
                  [4., 5., 6.]])
b = torch.tensor([[10., 20., 30.],
                  [40., 50., 60.]])

print(a + b)       # cell by cell
print(a * b)       # cell by cell, NOT matrix maths
print(a * 2)       # one number meets every cell
print(a ** 2)
print(a.sum(), a.mean())
print(a.sum(dim=0))  # down the columns
print(a.sum(dim=1))  # along the rows
