import torch
from torch.export import Dim
from network import NeuralNetwork

model = NeuralNetwork()
model.load_state_dict(torch.load("model.pth", weights_only=True))
model.eval()

example = (torch.rand(2, 1, 28, 28),)          # two pictures as the example
batch = Dim("batch")                            # "the first size can change"
exported = torch.export.export(model, example, dynamic_shapes={"x": {0: batch}})
print(exported.graph_signature.user_inputs, "->", exported.graph_signature.user_outputs)
torch.export.save(exported, "model.pt2")
print("saved model.pt2 (any batch size)")
