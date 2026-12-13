import torch

from common import NeuralNetwork, test_accuracy

torch.manual_seed(1729)
model = NeuralNetwork()            # a brand-new program: fresh, random knobs
print(f"test accuracy: {test_accuracy(model):.1f}%")
