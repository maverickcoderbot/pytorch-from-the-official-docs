import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split
from fashion import NeuralNetwork, get_data, train_one_epoch, evaluate

train_data, _ = get_data()
gen = torch.Generator().manual_seed(1729)
train_part, val_part = random_split(train_data, [50_000, 10_000], generator=gen)
val_loader = DataLoader(val_part, batch_size=64)
loss_fn = nn.CrossEntropyLoss()

for n in [50_000, 500]:                          # all the pictures vs. just 500
    torch.manual_seed(1729)
    model = NeuralNetwork()
    data = Subset(train_part, range(n))
    loader = DataLoader(data, batch_size=64, shuffle=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.1)
    for epoch in range(10):
        train_one_epoch(model, loader, loss_fn, optimizer)
        _, val_acc = evaluate(model, val_loader, loss_fn)
        scheduler.step()
    print(f"{n:6,d} training pictures -> val acc {val_acc:.2%}")
