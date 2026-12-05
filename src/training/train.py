from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data.dataset import CifakeDataset
from src.data.transforms import build_transforms
from src.models.cnn import SimpleCNN


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str | None) -> torch.device:
    if name is None or name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrainement du CNN sur CIFAKE")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += images.size(0)

        if max_batches is not None and batch_idx + 1 >= max_batches:
            break
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += images.size(0)

        if max_batches is not None and batch_idx + 1 >= max_batches:
            break
    return running_loss / total, correct / total


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg["project"]["seed"]))
    device = resolve_device(args.device or cfg["training"].get("device", "auto"))

    raw_dir = ROOT / cfg["data"]["raw_dir"]
    processed_dir = ROOT / cfg["data"]["processed_dir"]
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = args.num_workers if args.num_workers is not None else int(cfg["data"]["num_workers"])
    epochs = args.epochs if args.epochs is not None else int(cfg["training"]["epochs"])
    lr = float(cfg["training"]["learning_rate"])
    weight_decay = float(cfg["training"]["weight_decay"])

    if args.smoke:
        num_workers = 0

    train_ds = CifakeDataset(processed_dir / "train.csv", raw_dir, build_transforms(train=True))
    val_ds = CifakeDataset(processed_dir / "val.csv", raw_dir, build_transforms(train=False))

    max_train_batches = None
    max_val_batches = None
    if args.smoke:
        train_ds = Subset(train_ds, range(min(512, len(train_ds))))
        val_ds = Subset(val_ds, range(min(256, len(val_ds))))
        epochs = 1
        max_train_batches = 5
        max_val_batches = 3

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin
    )

    model = SimpleCNN(num_classes=int(cfg["model"]["num_classes"])).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else ROOT / "outputs" / "checkpoints"
    log_dir = Path(args.log_dir) if args.log_dir else ROOT / "outputs" / "logs"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"device={device} | epochs={epochs} | batch={batch_size} | lr={lr}")
    print(f"train={len(train_ds)} | val={len(val_ds)} | smoke={args.smoke}")

    best_acc = -1.0
    patience_counter = 0
    history = []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, max_train_batches
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, max_val_batches)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )

        improved = val_acc > best_acc
        if improved:
            best_acc = val_acc
            torch.save(model.state_dict(), checkpoint_dir / "best_model.pth")
            patience_counter = 0
        else:
            patience_counter += 1

        marker = " *" if improved else ""
        print(
            f"epoch {epoch:02d}/{epochs:02d} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}{marker}"
        )

        if patience_counter >= args.patience:
            print(f"Early stopping (pas d'amelioration depuis {args.patience} epochs).")
            break

    pd.DataFrame(history).to_csv(log_dir / "history.csv", index=False)
    print(f"Meilleure val acc: {best_acc:.4f}")
    print(f"Modele sauvegarde: {checkpoint_dir / 'best_model.pth'}")
    print(f"Historique: {log_dir / 'history.csv'}")


if __name__ == "__main__":
    main()
