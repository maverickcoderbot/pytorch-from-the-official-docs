# Ask the fine-tuned model about pictures it never trained on.
import os

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("part14/resnet18_finetune.pth", weights_only=True))
model.eval()

classes = ["ants", "bees"]
val_dir = "data/hymenoptera_data/val"
for true_class in classes:
    for name in sorted(os.listdir(os.path.join(val_dir, true_class)))[:3]:
        img = tf(Image.open(os.path.join(val_dir, true_class, name)).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            probs = model(img).softmax(1)[0]
        guess = classes[probs.argmax()]
        print(f"{true_class}/{name:<28} -> {guess} ({100 * probs.max():.0f}%)")
