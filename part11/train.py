import os

import torch

from common import NeuralNetwork, test_accuracy, train_one_epoch

torch.manual_seed(1729)
model = NeuralNetwork()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

loss = train_one_epoch(model, optimizer)
print(f"after epoch 1: test accuracy {test_accuracy(model):.1f}%")

# 1. just the knobs, for using the model later
torch.save(model.state_dict(), "model_weights.pth")

# 2. a checkpoint: everything needed to carry on training
torch.save({
    "epoch": 1,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "loss": loss,
    "rng_state": torch.get_rng_state(),    # so the shuffle carries on too
}, "checkpoint.pth")

for f in ["model_weights.pth", "checkpoint.pth"]:
    print(f"{f}: {os.path.getsize(f):,} bytes")
