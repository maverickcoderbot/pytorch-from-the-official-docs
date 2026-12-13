import torch

# 1. From a Python list (like a list of lists)
data = [[1, 2, 3], [4, 5, 6]]
t = torch.tensor(data)
print(t)

# 2. Whole numbers or decimals? PyTorch picks a type
print(torch.tensor([1, 2, 3]).dtype)
print(torch.tensor([1.0, 2.5, 3.0]).dtype)

# 3. Filled tensors: you give the shape
print(torch.zeros(2, 3))
print(torch.ones(2, 3))

# 4. Random numbers, made repeatable with a seed
torch.manual_seed(1729)
print(torch.rand(2, 3))
print(torch.rand(2, 3))
torch.manual_seed(1729)
print(torch.rand(2, 3))
