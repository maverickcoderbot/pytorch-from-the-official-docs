import torch

a = torch.tensor([1., 2., 3.])
b = a + 1          # new tensor, a is untouched
print(a, b)

a.add_(1)          # trailing _ = change a itself
print(a)

# In-place on a view also changes the original
grid = torch.zeros(2, 3)
first_row = grid[0]
first_row.add_(5)
print(grid)

# clone() makes a real copy
safe = grid.clone()
safe.add_(1)
print(grid)
print(safe)
