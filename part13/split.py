import torch
from torch.utils.data import random_split
from fashion import get_data

train_data, test_data = get_data()
print("train:", len(train_data), "test:", len(test_data))

# Keep 10,000 training pictures aside to check the model while we train
gen = torch.Generator().manual_seed(1729)
train_part, val_part = random_split(train_data, [50_000, 10_000], generator=gen)
print("train part:", len(train_part), "validation part:", len(val_part))
print("first validation pictures:", val_part.indices[:5])

# Same seed -> exactly the same split, every time
gen = torch.Generator().manual_seed(1729)
_, again = random_split(train_data, [50_000, 10_000], generator=gen)
print("same split again:", again.indices[:5] == val_part.indices[:5])
