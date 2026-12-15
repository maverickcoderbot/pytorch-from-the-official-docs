# Part 14's model (ResNet18, fine-tuned on ants vs bees), one training step at a time,
# four ways: plain float32 / mixed precision / torch.compile / both.
# Same 64 pictures every step, already on the GPU, so we time the model and not the disk.
import sys
import time

import numpy as np
import torch
from torch import nn
from torchvision import datasets, models, transforms

mode = sys.argv[1]           # fp32 | amp | compile | compile+amp
use_amp = "amp" in mode
use_compile = "compile" in mode

torch.manual_seed(1729)
tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
data = datasets.ImageFolder("data/hymenoptera_data/train", tf)
X = torch.stack([data[i][0] for i in range(64)]).to("cuda")
y = torch.tensor([data[i][1] for i in range(64)]).to("cuda")

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to("cuda")
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
step_model = torch.compile(model) if use_compile else model


def step():
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        loss = loss_fn(step_model(X), y)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
    return loss


def timed():
    torch.cuda.synchronize()
    start = time.perf_counter()
    loss = step()
    torch.cuda.synchronize()
    return time.perf_counter() - start, loss


first, _ = timed()                       # includes compiling, if any
for _ in range(5):                       # warm-up
    timed()
times = [timed()[0] for _ in range(30)]
print(f"{mode:>12}: first step {first:6.2f} s | median step {1000 * np.median(times):6.1f} ms"
      f" | peak memory {torch.cuda.max_memory_allocated() / 1024**2:6.0f} MB")
