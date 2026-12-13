import torch

from common import NeuralNetwork, test_accuracy, train_one_epoch

model = NeuralNetwork()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

checkpoint = torch.load("checkpoint.pth", weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
torch.set_rng_state(checkpoint["rng_state"])
epoch = checkpoint["epoch"]
print(f"resuming after epoch {epoch} (last loss {checkpoint['loss']:.4f})")

loss = train_one_epoch(model, optimizer)
epoch += 1
print(f"after epoch {epoch}: test accuracy {test_accuracy(model):.1f}%")

torch.save({
    "epoch": epoch,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "loss": loss,
    "rng_state": torch.get_rng_state(),
}, "checkpoint.pth")
