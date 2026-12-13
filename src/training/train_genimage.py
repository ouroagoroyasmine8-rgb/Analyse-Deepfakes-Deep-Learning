"""Fine-tuning du ViT-Small/16 sur Tiny-GenImage, en 224x224, sur GPU.

- Poids de départ : ImageNet-21k -> 1k (timm), le même modèle que pour CIFAKE.
- AdamW + warmup puis décroissance cosinus, précision mixte (AMP) pour tenir dans 4 Go de VRAM.
- Sélection du modèle et early stopping sur l'AUC de validation ; un checkpoint par epoch.
- Le jeu de test n'est jamais utilisé ici.

    python src/training/train_genimage.py            # entraînement complet
    python src/training/train_genimage.py --smoke    # vérification rapide (quelques batches)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import timm
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data.genimage_dataset import GenImageDataset, build_genimage_transforms


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUC ROC par les rangs (Mann-Whitney), sans scikit-learn : dans l'environnement GPU,
    une DLL de scikit-learn est bloquée par la stratégie de contrôle des applications de Windows."""
    labels = np.asarray(labels).astype(bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = np.asarray(scores)[order]
    # rangs moyens en cas d'égalité
    _, first, counts = np.unique(sorted_scores, return_index=True, return_counts=True)
    avg = first + (counts - 1) / 2.0 + 1
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def build_model(cfg: dict, pretrained: bool) -> nn.Module:
    return timm.create_model(cfg["model"]["name"], pretrained=pretrained, num_classes=int(cfg["model"]["num_classes"]))


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tuning ViT sur Tiny-GenImage")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "genimage.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    set_seed(int(cfg["project"]["seed"]))
    tr = cfg["training"]
    device = torch.device("cuda" if torch.cuda.is_available() and tr["device"] in ("auto", "cuda") else "cpu")
    amp = bool(tr["amp"]) and device.type == "cuda"
    epochs = args.epochs or int(tr["epochs"])

    model = build_model(cfg, pretrained=True).to(device)
    mean, std = model.pretrained_cfg["mean"], model.pretrained_cfg["std"]
    raw, processed = ROOT / cfg["data"]["raw_dir"], ROOT / cfg["data"]["processed_dir"]
    train_ds = GenImageDataset(processed / "train.csv", raw, build_genimage_transforms(True, cfg, mean, std))
    val_ds = GenImageDataset(processed / "val.csv", raw, build_genimage_transforms(False, cfg, mean, std))
    workers = int(cfg["data"]["num_workers"])
    if args.smoke:
        train_ds, val_ds = Subset(train_ds, range(256)), Subset(val_ds, range(128))
        epochs, workers = 1, 0

    bs = int(tr["batch_size"])
    g = torch.Generator().manual_seed(int(cfg["project"]["seed"]))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=True,
                              generator=g, persistent_workers=workers > 0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=bs * 2, shuffle=False, num_workers=workers, pin_memory=True,
                            persistent_workers=workers > 0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tr["learning_rate"]),
                                  weight_decay=float(tr["weight_decay"]))
    total_steps = epochs * len(train_loader)
    warmup = max(1, int(float(tr["warmup_ratio"]) * total_steps))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = nn.CrossEntropyLoss()

    out = cfg["outputs"]
    ckpt_dir, log_dir = ROOT / out["checkpoint_dir"], ROOT / out["log_dir"]
    if args.smoke:
        ckpt_dir, log_dir = ckpt_dir / "smoke", log_dir / "smoke"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best_vit_genimage.pth"
    (log_dir / "run_config.json").write_text(json.dumps({"config": cfg, "device": str(device), "amp": amp,
                                                         "n_train": len(train_ds), "n_val": len(val_ds)},
                                                        indent=2), encoding="utf-8")
    print(f"device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}) | amp={amp} | "
          f"train={len(train_ds)} val={len(val_ds)} | batch={bs} | epochs={epochs} | steps={total_steps}", flush=True)

    best_auc, bad, history = -1.0, 0, []
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for step, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            loss_sum += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            seen += x.size(0)
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} | loss {loss_sum / seen:.4f} "
                      f"acc {correct / seen:.4f} | {time.time() - start:.0f}s", flush=True)

        probs, labels = predict(model, val_loader, device, amp)
        val_auc = roc_auc(labels, probs)
        val_acc = float(((probs >= 0.5) == labels).mean())
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, "train_acc": correct / seen,
                        "val_acc": val_acc, "val_auc": val_auc, "seconds": time.time() - start})
        pd.DataFrame(history).to_csv(log_dir / "history.csv", index=False)
        torch.save(model.state_dict(), ckpt_dir / "last_vit_genimage.pth")
        improved = val_auc > best_auc or (epoch == 1 and math.isnan(val_auc))
        if improved:
            best_auc, bad = val_auc, 0
            torch.save(model.state_dict(), best_path)
        else:
            bad += 1
        print(f"epoch {epoch:02d}/{epochs} | train loss {loss_sum / seen:.4f} acc {correct / seen:.4f} | "
              f"val acc {val_acc:.4f} AUC {val_auc:.4f} | {time.time() - start:.0f}s{' *' if improved else ''}",
              flush=True)
        if bad >= int(tr["patience"]):
            print("Early stopping (AUC de validation sans amélioration).")
            break

    print(f"Meilleure AUC val : {best_auc:.4f} | modèle : {best_path}")
    print("Étape suivante : evaluate_genimage.py (seuil choisi sur val, puis test).")


if __name__ == "__main__":
    main()
