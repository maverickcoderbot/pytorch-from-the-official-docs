# What if the example has only ONE picture and we still ask for "any batch size"?
import torch
from torch.export import Dim
from network import NeuralNetwork

model = NeuralNetwork().eval()
example = (torch.rand(1, 1, 28, 28),)
try:
    torch.export.export(model, example, dynamic_shapes={"x": {0: Dim("batch")}})
    print("exported OK")
except Exception as err:
    print(type(err).__name__ + ":")
    print("\n".join(str(err).splitlines()[:4]))
