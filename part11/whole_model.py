import torch

from common import NeuralNetwork

model = NeuralNetwork()
torch.save(model, "whole_model.pth")        # the whole object, not just the knobs

try:
    torch.load("whole_model.pth")           # weights_only=True is the default
except Exception as e:
    print(type(e).__name__)
    print(e)
