import onnx
from onnx.reference import ReferenceEvaluator   # onnx's own simple runner
from torchvision import datasets
from torchvision.transforms import ToTensor

onnx_model = onnx.load("model.onnx")
onnx.checker.check_model(onnx_model)            # is the file well formed?
print("check_model: OK")
print("inputs: ", [i.name for i in onnx_model.graph.input])
print("outputs:", [o.name for o in onnx_model.graph.output])
print("ops:    ", [node.op_type for node in onnx_model.graph.node])

test_data = datasets.FashionMNIST(root="data", train=False, download=True, transform=ToTensor())
x, y = test_data[0]
runner = ReferenceEvaluator(onnx_model)
(logits,) = runner.run(None, {"x": x.unsqueeze(0).numpy()})   # plain NumPy in, NumPy out
print("picture 0, ONNX answer:", logits.argmax(), "(9 = Ankle boot)")
