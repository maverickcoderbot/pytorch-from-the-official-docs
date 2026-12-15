# No class code here: no "import network", no NeuralNetwork
import torch
from torchvision import datasets
from torchvision.transforms import ToTensor

classes = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

exported = torch.export.load("model.pt2")
model = exported.module()                       # a callable model again

test_data = datasets.FashionMNIST(root="data", train=False, download=True, transform=ToTensor())
x, y = test_data[0]
with torch.inference_mode():
    probs = model(x.unsqueeze(0)).softmax(dim=1)[0]
print(f"picture 0: really a {classes[y]}")
print(f"  {classes[probs.argmax()]:12s} {probs.max().item():.1%}")

batch = torch.stack([test_data[i][0] for i in range(4)])   # 4 pictures at once
try:
    print("batch of 4:", model(batch).argmax(dim=1).tolist())
except Exception as err:
    print("batch of 4:", type(err).__name__, str(err).splitlines()[0])
