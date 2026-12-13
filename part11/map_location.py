import torch

print("GPU visible:", torch.cuda.is_available())

checkpoint = torch.load("checkpoint.pth", map_location="cpu", weights_only=True)
weights = checkpoint["model_state_dict"]["linear_relu_stack.0.weight"]
print("loaded to:", weights.device, "| epoch", checkpoint["epoch"])
