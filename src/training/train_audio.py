"""Entraînement du CNN audio sur ASVspoof 2019 LA (train), validation sur dev.

- Loss CrossEntropy pondérée (classes déséquilibrées : ~9 FAKE pour 1 REAL).
- Sélection du modèle et early stopping sur l'EER dev (l'accuracy est
  trompeuse avec ce déséquilibre).
- --smoke : petit sous-ensemble équilibré, 1 epoch, sur CPU, en quelques
  dizaines de secondes. Sorties dans un sous-dossier smoke/.

Usage :
    python src/training/train_audio.py --smoke
    python src/training/train_audio.py --checkpoint-dir ... --log-dir ...
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data.audio_dataset import AudioDataset, balanced_indices
from src.models.audio_cnn import build_audio_model
from src.utils.audio_metrics import compute_eer, predict_proba, safe_auc


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str | None) -> torch.device:
    if name is None or name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def class_weights_from_labels(labels: list[int], num_classes: int = 2) -> torch.Tensor:
    """Poids w_c = n / (num_classes * n_c) : la classe rare (REAL) pèse plus."""
    counts = np.bincount(np.asarray(labels), minlength=num_classes).astype(np.float64)
    if (counts == 0).any():
        raise ValueError(f"Une classe est absente du train : {counts.tolist()}")
    return torch.tensor(counts.sum() / (num_classes * counts), dtype=torch.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraînement du CNN audio (ASVspoof 2019 LA)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "audio.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true", help="test rapide CPU sur un mini sous-ensemble")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    device = resolve_device(args.device or cfg["training"].get("device", "auto"))

    data_cfg, train_cfg = cfg["data"], cfg["training"]
    raw_dir = ROOT / data_cfg["raw_dir"]
    processed_dir = ROOT / data_cfg["processed_dir"]
    epochs = args.epochs if args.epochs is not None else int(train_cfg["epochs"])
    patience = args.patience if args.patience is not None else int(train_cfg["patience"])
    batch_size = args.batch_size if args.batch_size is not None else int(train_cfg["batch_size"])
    num_workers = args.num_workers if args.num_workers is not None else int(data_cfg["num_workers"])
    lr = float(train_cfg["learning_rate"])
    weight_decay = float(train_cfg["weight_decay"])

    common = dict(sample_rate=int(data_cfg["sample_rate"]), clip_seconds=float(data_cfg["clip_seconds"]))
    train_ds = AudioDataset(processed_dir / "train.csv", raw_dir, train=True, **common)
    dev_ds = AudioDataset(processed_dir / "dev.csv", raw_dir, train=False, **common)
    train_labels = train_ds.labels

    if args.smoke:
        smoke = cfg["smoke"]
        train_idx = balanced_indices(train_ds.labels, int(smoke["train_per_class"]), seed)
        dev_idx = balanced_indices(dev_ds.labels, int(smoke["dev_per_class"]), seed)
        train_labels = [train_ds.labels[i] for i in train_idx]
        train_ds, dev_ds = Subset(train_ds, train_idx), Subset(dev_ds, dev_idx)
        epochs, num_workers = 1, 0
        batch_size = args.batch_size if args.batch_size is not None else int(smoke["batch_size"])

    pin = device.type == "cuda"
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=pin, generator=generator, persistent_workers=num_workers > 0)
    dev_loader = DataLoader(dev_ds, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers,
                            pin_memory=pin, persistent_workers=num_workers > 0)

    model = build_audio_model(cfg).to(device)
    weights = class_weights_from_labels(train_labels).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    out_cfg = cfg["outputs"]
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else ROOT / out_cfg["checkpoint_dir"]
    log_dir = Path(args.log_dir) if args.log_dir else ROOT / out_cfg["log_dir"]
    if args.smoke:  # ne jamais écraser un vrai run avec un smoke test
        checkpoint_dir, log_dir = checkpoint_dir / "smoke", log_dir / "smoke"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / "best_audio_cnn.pth"

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"device={device} | epochs={epochs} | batch={batch_size} | lr={lr} | params={n_params:,}")
    print(f"train={len(train_ds)} | dev={len(dev_ds)} | smoke={args.smoke}")
    print(f"poids de classe (REAL, FAKE) = {[round(w, 3) for w in weights.tolist()]}")

    # Trace des réglages effectifs du run (reproductibilité)
    run_info = {"config": cfg, "effective": {"epochs": epochs, "patience": patience, "batch_size": batch_size,
                "num_workers": num_workers, "device": str(device), "smoke": args.smoke,
                "class_weights": weights.tolist(), "n_train": len(train_ds), "n_dev": len(dev_ds)}}
    (log_dir / "run_config.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    best_eer, patience_counter, history = float("inf"), 0, []
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for waves, labels in train_loader:
            waves = waves.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(waves)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * waves.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += waves.size(0)
        train_loss, train_acc = running_loss / total, correct / total

        dev_probs, dev_labels, dev_loss = predict_proba(model, dev_loader, device, criterion)
        dev_eer, dev_thr = compute_eer(dev_labels, dev_probs)
        dev_auc = safe_auc(dev_labels, dev_probs)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "dev_loss": dev_loss, "dev_eer": dev_eer, "dev_auc": dev_auc,
                        "dev_eer_threshold": dev_thr, "seconds": time.time() - start})

        # EER non calculable (une seule classe) : on garde au moins le 1er modèle
        improved = dev_eer < best_eer or (epoch == 1 and np.isnan(dev_eer))
        if improved:
            best_eer, patience_counter = dev_eer, 0
            torch.save(model.state_dict(), best_path)
        else:
            patience_counter += 1
        # Historique écrit à chaque epoch : rien n'est perdu si Colab coupe
        pd.DataFrame(history).to_csv(log_dir / "history.csv", index=False)

        print(f"epoch {epoch:02d}/{epochs:02d} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"dev loss {dev_loss:.4f} EER {dev_eer:.4f} AUC {dev_auc:.4f} | "
              f"{time.time() - start:.0f}s{' *' if improved else ''}")
        if patience_counter >= patience:
            print(f"Early stopping (EER dev sans amélioration depuis {patience} epochs).")
            break

    print(f"Meilleur EER dev : {best_eer:.4f}")
    print(f"Modèle sauvegardé : {best_path}")
    print(f"Historique : {log_dir / 'history.csv'}")
    print("Étape suivante : evaluate_audio.py --split dev (choix du seuil), puis --split eval.")


if __name__ == "__main__":
    main()
