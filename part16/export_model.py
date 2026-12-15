import torch
from network import NeuralNetwork    # class code: needed only to export

model = NeuralNetwork()
model.load_state_dict(torch.load("model.pth", weights_only=True))
model.eval()

example = (torch.rand(1, 1, 28, 28),)          # one example input
exported = torch.export.export(model, example)
print(exported.graph_signature.user_inputs, "->", exported.graph_signature.user_outputs)
for node in exported.graph.nodes:
    if node.op == "call_function":
        print("  ", node.target)
torch.export.save(exported, "model.pt2")
print("saved model.pt2")
