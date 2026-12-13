import torch

t = torch.tensor([[1, 2, 3],
                  [4, 5, 6]])

print(t[0])        # first row
print(t[:, 0])     # first column
print(t[1, 2])     # row 1, column 2
print(t[1, 2].item())  # as a plain Python number
print(t[:, 1:])    # every row, columns 1 to the end

t[:, 1] = 0        # change a whole column at once
print(t)
