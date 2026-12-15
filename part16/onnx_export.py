import torch
from network import NeuralNetwork

model = NeuralNetwork()
model.load_state_dict(torch.load("model.pth", weights_only=True))
model.eval()

example = (torch.rand(1, 1, 28, 28),)
onnx_program = torch.onnx.export(model, example, dynamo=True)
onnx_program.save("model.onnx")
print("saved model.onnx")
