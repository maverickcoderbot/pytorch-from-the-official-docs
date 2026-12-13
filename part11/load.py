import torch

from common import NeuralNetwork, test_accuracy

torch.manual_seed(1729)
model = NeuralNetwork()                     # random knobs...
print(f"before loading: {test_accuracy(model):.1f}%")

state = torch.load("model_weights.pth", weights_only=True)
print(model.load_state_dict(state))         # ...replaced by the saved ones
model.eval()
print(f"after loading:  {test_accuracy(model):.1f}%")
