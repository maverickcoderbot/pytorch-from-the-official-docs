import torch

t = torch.arange(12)       # 0, 1, ..., 11
print(t)
print(t.shape)

grid = t.view(3, 4)        # same 12 numbers, 3 rows of 4
print(grid)
print(t.view(2, -1).shape) # -1 = "work it out for me"

grid[0, 0] = 100           # change the view...
print(t[0])                # ...the original changed too

# permute: swap the order of the dimensions
swapped = grid.permute(1, 0)
print(swapped.shape)

flat = swapped.reshape(12) # works (makes a copy here)
print(flat)
try:
    swapped.view(12)
except RuntimeError as err:
    print("view failed:", err)

# squeeze / unsqueeze: remove / add a size-1 dimension
x = torch.zeros(1, 3, 1)
print(x.squeeze().shape)
print(x.squeeze().unsqueeze(0).shape)
