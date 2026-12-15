# A different folder: no clothes package, no ClothesNet class. Just the exported file.
import torch
from PIL import Image
from torchvision.transforms import ToTensor

model = torch.export.load("clothes.pt2").module()
x = ToTensor()(Image.open("sneaker.png").convert("L")).unsqueeze(0)
with torch.inference_mode():
    print("class number:", model(x).argmax(1).item())   # 7 = Sneaker
