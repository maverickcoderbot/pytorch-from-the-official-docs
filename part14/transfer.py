# The official transfer learning tutorial
# (docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html), without the plots, plus a seed.
#   uv run part14/transfer.py finetune   -> pretrained ResNet18, train every layer
#   uv run part14/transfer.py frozen     -> pretrained ResNet18, train only the new last layer
#   uv run part14/transfer.py scratch    -> same network, random start (no borrowing)
import os
import sys
from tempfile import TemporaryDirectory

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torchvision import datasets, models, transforms

mode = sys.argv[1]
torch.manual_seed(1729)

data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

data_dir = 'data/hymenoptera_data'
image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
                  for x in ['train', 'val']}
dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=4, shuffle=True, num_workers=4)
               for x in ['train', 'val']}
dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"


def train_model(model, criterion, optimizer, scheduler, num_epochs=25):
    with TemporaryDirectory() as tempdir:
        best_model_params_path = os.path.join(tempdir, 'best_model_params.pt')
        torch.save(model.state_dict(), best_model_params_path)
        best_acc = 0.0
        for epoch in range(num_epochs):
            for phase in ['train', 'val']:
                if phase == 'train':
                    model.train()
                else:
                    model.eval()
                running_loss = 0.0
                running_corrects = 0
                for inputs, labels in dataloaders[phase]:
                    inputs = inputs.to(device)
                    labels = labels.to(device)
                    optimizer.zero_grad()
                    with torch.set_grad_enabled(phase == 'train'):
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)
                        if phase == 'train':
                            loss.backward()
                            optimizer.step()
                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)
                if phase == 'train':
                    scheduler.step()
                epoch_loss = running_loss / dataset_sizes[phase]
                epoch_acc = running_corrects.double() / dataset_sizes[phase]
                if phase == 'val':
                    print(f'Epoch {epoch:>2}/{num_epochs - 1}  val Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
                if phase == 'val' and epoch_acc > best_acc:
                    best_acc = epoch_acc
                    torch.save(model.state_dict(), best_model_params_path)
        print(f'Best val Acc: {best_acc:4f}')
        model.load_state_dict(torch.load(best_model_params_path, weights_only=True))
    return model


if __name__ == "__main__":          # needed: the DataLoader workers import this file again
    print(f"Using {device} device, mode: {mode}")
    weights = None if mode == "scratch" else 'IMAGENET1K_V1'
    model = models.resnet18(weights=weights)
    if mode == "frozen":
        for param in model.parameters():
            param.requires_grad = False          # freeze everything we borrowed
    model.fc = nn.Linear(model.fc.in_features, 2)  # a new last layer: 2 answers, ants or bees
    model = model.to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable weights: {trainable:,}")

    criterion = nn.CrossEntropyLoss()
    params = model.fc.parameters() if mode == "frozen" else model.parameters()
    optimizer = optim.SGD(params, lr=0.001, momentum=0.9)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    model = train_model(model, criterion, optimizer, scheduler, num_epochs=25)
    torch.save(model.state_dict(), f"part14/resnet18_{mode}.pth")
