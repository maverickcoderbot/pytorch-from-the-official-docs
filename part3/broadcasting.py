import torch

grid = torch.tensor([[1, 2, 3],
                     [4, 5, 6]])
row = torch.tensor([10, 20, 30])
col = torch.tensor([100, 200])

# Line the shapes up from the RIGHT:
#   grid: (2, 3)
#   row:     (3)   -> 3 == 3, missing dim counts as 1
print(grid + row)

#   col:     (2)   -> 3 vs 2: no match, no 1 -> error
# Fix: make col a column, shape (2, 1)
col2 = col.unsqueeze(1)
print(col2.shape)
print(col2)
#   grid: (2, 3)
#   col2: (2, 1)   -> 3 vs 1: ok, 2 == 2: ok
print(grid + col2)

# Result shape = the bigger size in each position
print((torch.ones(4, 1) + torch.ones(1, 5)).shape)
