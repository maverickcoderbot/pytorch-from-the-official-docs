import math

import torch
from torch import nn

from common import NeuralNetwork, train_dataloader

torch.manual_seed(1729)
model = NeuralNetwork()
loss_fn = nn.CrossEntropyLoss()

X, y = next(iter(train_dataloader))
pred = model(X)                      # 64 rows of 10 scores ("logits")
print("pred shape:", pred.shape, " answers shape:", y.shape)
loss = loss_fn(pred, y)
print("loss on one batch:", loss)
print("'no idea' for 10 classes:", math.log(10))
