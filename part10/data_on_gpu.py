# Same model, same training steps, but every picture is already sitting on the device.
# No file reading, no picture-by-picture transforms: only the model's own work is timed.
import time

import torch
from torch import nn
from torchvision import datasets

training_data = datasets.FashionMNIST(root="data", train=True, download=True)


def one_epoch(device):
    torch.manual_seed(1729)
    X_all = (training_data.data.unsqueeze(1).float() / 255).to(device)   # 60,000 pictures at once
    y_all = training_data.targets.to(device)
    model = nn.Sequential(nn.Flatten(), nn.Linear(28*28, 512), nn.ReLU(),
                          nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

    def steps(n):
        for i in range(0, n, 64):
            loss = loss_fn(model(X_all[i:i+64]), y_all[i:i+64])
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        if device == "cuda":
            torch.cuda.synchronize()     # wait for the GPU to finish before stopping the clock

    steps(640)                           # warm-up: ten batches, not timed
    start = time.perf_counter()
    steps(60000)
    return time.perf_counter() - start


for device in ["cpu", "cuda"]:
    print(f"[{device}] 60,000 pictures, already in memory: {one_epoch(device):.1f} s")
