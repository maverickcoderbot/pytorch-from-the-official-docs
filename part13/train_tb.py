import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from fashion import NeuralNetwork, get_data, train_one_epoch, evaluate

train_data, test_data = get_data()
gen = torch.Generator().manual_seed(1729)
train_part, val_part = random_split(train_data, [50_000, 10_000], generator=gen)
val_loader = DataLoader(val_part, batch_size=64)
loss_fn = nn.CrossEntropyLoss()

for name in ["constant", "steplr"]:
    torch.manual_seed(1729)                      # same start for both runs
    model = NeuralNetwork()
    train_loader = DataLoader(train_part, batch_size=64, shuffle=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = None
    if name == "steplr":                         # every 4 epochs: lr x 0.1
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.1)
    writer = SummaryWriter(f"runs/{name}")
    print(f"--- {name} ---")
    for epoch in range(1, 11):
        lr = optimizer.param_groups[0]["lr"]
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn)
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("accuracy/val", val_acc, epoch)
        writer.add_scalar("lr", lr, epoch)
        print(f"epoch {epoch:2d}  lr {lr:.4f}  train {train_loss:.4f}  "
              f"val {val_loss:.4f}  val acc {val_acc:.2%}")
        if scheduler:
            scheduler.step()                     # after the epoch, as the docs say
    writer.close()

# The test set is used once, at the very end
_, test_acc = evaluate(model, DataLoader(test_data, batch_size=64), loss_fn)
print(f"steplr model, test accuracy: {test_acc:.2%}")
torch.save(model.state_dict(), "model.pth")
print("saved model.pth")
