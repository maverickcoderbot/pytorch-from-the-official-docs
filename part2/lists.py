import torch

prices = [1, 2, 3]
print(prices + [10, 20, 30])   # Python list: glues lists together
print(prices * 2)              # Python list: repeats the list

t = torch.tensor(prices)
print(t + torch.tensor([10, 20, 30]))  # tensor: adds number by number
print(t * 2)                           # tensor: doubles every number
