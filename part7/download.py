import torch
from torchvision import datasets
from torchvision.transforms import v2

to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])

training_data = datasets.FashionMNIST(
    root="data", train=True, download=True, transform=to_tensor
)
test_data = datasets.FashionMNIST(
    root="data", train=False, download=True, transform=to_tensor
)

print("training pictures:", len(training_data))
print("test pictures:    ", len(test_data))

img, label = training_data[0]          # a Dataset works like a list
print("picture 0:", img.shape, img.dtype)
print("label 0:  ", label, "=", training_data.classes[label])
print("classes:  ", training_data.classes)
