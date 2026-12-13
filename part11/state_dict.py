import torch

from common import NeuralNetwork

torch.manual_seed(1729)
model = NeuralNetwork()

for name, tensor in model.state_dict().items():
    print(f"{name:<30} {tuple(tensor.shape)}")
print("numbers in total:", sum(t.numel() for t in model.state_dict().values()))

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
print("optimizer keys:", list(optimizer.state_dict().keys()))
print("lr:", optimizer.state_dict()["param_groups"][0]["lr"])
