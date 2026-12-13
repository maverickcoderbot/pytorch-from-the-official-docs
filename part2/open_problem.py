import torch

grid = torch.tensor([[1, 2, 3],
                     [4, 5, 6]])
row = torch.tensor([10, 20, 30])
col = torch.tensor([100, 200])

print(grid.shape, row.shape)
print(grid + row)

print(grid.shape, col.shape)
print(grid + col)
