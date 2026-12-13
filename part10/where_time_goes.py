# Where does the time go? Just reading the pictures, with no model at all.
import time

import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

training_data = datasets.FashionMNIST(root="data", train=True, download=True, transform=ToTensor())
loader = DataLoader(training_data, batch_size=64)

start = time.perf_counter()
for X, y in loader:
    pass
print(f"one pass over 60,000 pictures, no model: {time.perf_counter() - start:.1f} s")

# The GPU's own speed: one big matrix multiplication, 4096 x 4096
a_cpu = torch.rand(4096, 4096)
start = time.perf_counter()
a_cpu @ a_cpu
print(f"4096x4096 matmul on cpu:  {1000 * (time.perf_counter() - start):.1f} ms")

a_gpu = a_cpu.to("cuda")
a_gpu @ a_gpu                      # warm-up: the first GPU call pays one-time setup costs
torch.cuda.synchronize()
start = time.perf_counter()
a_gpu @ a_gpu
torch.cuda.synchronize()           # GPU work runs in the background: wait for it before stopping the clock
print(f"4096x4096 matmul on cuda: {1000 * (time.perf_counter() - start):.1f} ms")
