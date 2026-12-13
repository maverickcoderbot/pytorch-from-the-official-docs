# Official "Learn the Basics: Build the Neural Network" (+ a seed)
import torch
from torch import nn

torch.manual_seed(1729)

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")


class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits


model = NeuralNetwork().to(device)
print(model)

X = torch.rand(1, 28, 28, device=device)   # a random "picture"
logits = model(X)
pred_probab = nn.Softmax(dim=1)(logits)
y_pred = pred_probab.argmax(1)
print("logits:", logits.detach())
print("probabilities:", pred_probab.detach())
print(f"Predicted class: {y_pred}")

# Every knob, layer by layer (named_parameters), and the total
for name, param in model.named_parameters():
    print(f"{name:26} {str(param.shape):24} {param.numel():>7}")
print("total knobs:", sum(p.numel() for p in model.parameters()))
