# Train with mixed precision, log to TensorBoard, save a checkpoint every epoch, resume if asked.
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter

from clothes.config import load
from clothes.data import ClothesDataset
from clothes.model import ClothesNet

CHECKPOINT = Path("checkpoints/last.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = load("train", epochs=args.epochs)
    print(cfg)

    torch.manual_seed(cfg.seed)
    full = ClothesDataset(cfg.data_dir / "train")
    train_set, val_set = random_split(full, [54_000, 6_000], generator=torch.Generator().manual_seed(cfg.seed))
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=512, num_workers=4)

    model = ClothesNet().to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scaler = torch.amp.GradScaler(cfg.device, enabled=cfg.amp)
    loss_fn = nn.CrossEntropyLoss()
    start_epoch = 1

    if args.resume and CHECKPOINT.exists():
        ckpt = torch.load(CHECKPOINT, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        print(f"resumed from {CHECKPOINT} (finished epoch {ckpt['epoch']})")

    writer = SummaryWriter("runs/clothes")
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(cfg.device), y.to(cfg.device)
            with torch.autocast(device_type=cfg.device, dtype=torch.float16, enabled=cfg.amp):
                loss = loss_fn(model(X), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            total_loss += loss.item() * len(X)

        model.eval()
        correct = 0
        with torch.no_grad():
            for X, y in val_loader:
                correct += (model(X.to(cfg.device)).argmax(1) == y.to(cfg.device)).sum().item()
        train_loss = total_loss / len(train_set)
        val_acc = 100 * correct / len(val_set)
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("accuracy/val", val_acc, epoch)
        print(f"epoch {epoch}/{cfg.epochs}: train loss {train_loss:.4f}, val accuracy {val_acc:.1f}%")

        CHECKPOINT.parent.mkdir(exist_ok=True)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch}, CHECKPOINT)
    writer.close()
    print(f"saved {CHECKPOINT}")
