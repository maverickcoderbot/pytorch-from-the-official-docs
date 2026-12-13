# Being a good neighbour on a shared GPU: measure, limit, free.
import torch
from torch import nn

MB = 1024 ** 2
free, total = torch.cuda.mem_get_info()
print(f"GPU memory free before we start: {free / MB:,.0f} MB of {total / MB:,.0f} MB")

model = nn.Sequential(nn.Flatten(), nn.Linear(28*28, 512), nn.ReLU(),
                      nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10)).to("cuda")
print(f"after moving the model:   {torch.cuda.memory_allocated() / MB:6.1f} MB allocated")

X = torch.rand(64, 1, 28, 28, device="cuda")
loss = model(X).sum()
loss.backward()
print(f"after one batch + backward: {torch.cuda.memory_allocated() / MB:6.1f} MB allocated")
print(f"peak so far:                {torch.cuda.max_memory_allocated() / MB:6.1f} MB")

# Promise to use at most a quarter of the card
torch.cuda.set_per_process_memory_fraction(0.25)
try:
    huge = torch.empty(6 * 1024 ** 3, dtype=torch.uint8, device="cuda")   # ask for 6 GB
except torch.OutOfMemoryError as e:
    print("OutOfMemoryError:", str(e))

# Give it back
del model, X, loss
torch.cuda.empty_cache()
print(f"after del + empty_cache:    {torch.cuda.memory_allocated() / MB:6.1f} MB allocated, "
      f"{torch.cuda.memory_reserved() / MB:.1f} MB reserved")
