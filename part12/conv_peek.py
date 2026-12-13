# What does a convolution "look for"? A 3x3 filter slides over the picture.
# Here we set one by hand: it lights up where dark changes to bright, left to right.
import torch
from torch import nn
from torchvision import datasets
from torchvision.transforms import ToTensor
from torchvision.utils import save_image

test_data = datasets.FashionMNIST(root="data", train=False, download=True, transform=ToTensor())
image, label = test_data[0]
print("picture:", test_data.classes[label], tuple(image.shape))

conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, padding=1, bias=False)
with torch.no_grad():
    conv.weight[:] = torch.tensor([[[[-1., 0., 1.],
                                     [-1., 0., 1.],
                                     [-1., 0., 1.]]]])
    edges = conv(image.unsqueeze(0))          # add a batch dimension: (1, 1, 28, 28)
print("after conv:", tuple(edges.shape))

pool = nn.MaxPool2d(2)
print("after pool:", tuple(pool(edges).shape))

save_image(image, "part12/picture.png")
save_image(edges.clamp(min=0) / edges.max(), "part12/edges.png")
print("saved part12/picture.png and part12/edges.png")
