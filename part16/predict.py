# predict.py: use the trained model, outside the training script
import sys
import torch
from torchvision import datasets
from torchvision.transforms import ToTensor
from network import NeuralNetwork, classes      # the class code

model = NeuralNetwork()
model.load_state_dict(torch.load("model.pth", weights_only=True))
model.eval()                                    # evaluation mode

test_data = datasets.FashionMNIST(root="data", train=False, download=True, transform=ToTensor())
index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
x, y = test_data[index]

with torch.inference_mode():                    # no gradients, no history
    logits = model(x.unsqueeze(0))              # a batch of one picture
    probs = logits.softmax(dim=1)[0]

top = probs.topk(3)
print(f"picture {index}: really a {classes[y]}")
for p, i in zip(top.values, top.indices):
    print(f"  {classes[i]:12s} {p.item():.1%}")
print("needs grad?", logits.requires_grad, "| inference tensor?", logits.is_inference())
