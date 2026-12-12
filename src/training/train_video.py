"""Entraînement du classifieur de visages FaceForensics++ (train), validation sur val.

- Une image = un visage extrait (src/data/video_faces.py) ; le score vidéo est la moyenne des images.
- Loss CrossEntropy pondérée (4 vidéos FAKE pour 1 REAL dans FF++ avec 4 méthodes).
- Sélection du modèle et early stopping sur l'AUC **vidéo** de val.
- Précision mixte automatique sur GPU (plus rapide sur T4), float32 sur CPU.
- --smoke : quelques vidéos par classe, 1 epoch, sur CPU. Sorties dans smoke/.

Usage :
    python src/training/train_video.py --smoke
    python src/training/train_video.py --checkpoint-dir ... --log-dir ...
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

from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD, build_transforms
from src.data.video_dataset import FrameDataset, aggregate_by_video, video_subset_indices
from src.models.video_cnn import build_video_model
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
    parser = argparse.ArgumentParser(description="Entraînement du classifieur vidéo (FaceForensics++)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "video.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true", help="test rapide CPU sur quelques vidéos")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    device = resolve_device(args.device or cfg["training"].get("device", "auto"))
    data_cfg, train_cfg = cfg["data"], cfg["training"]
    interim_dir = ROOT / data_cfg["interim_dir"]
    epochs = args.epochs if args.epochs is not None else int(train_cfg["epochs"])
    patience = args.patience if args.patience is not None else int(train_cfg["patience"])
    batch_size = args.batch_size if args.batch_size is not None else int(train_cfg["batch_size"])
    num_workers = args.num_workers if args.num_workers is not None else int(data_cfg["num_workers"])

    train_tf = build_transforms(train=True, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    eval_tf = build_transforms(train=False, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    train_full = FrameDataset(interim_dir / "frames_train.csv", interim_dir, train_tf)
    val_full = FrameDataset(interim_dir / "frames_val.csv", interim_dir, eval_tf)
    train_idx = list(range(len(train_full)))
    val_idx = list(range(len(val_full)))
    if args.smoke:
        per_class = int(cfg["smoke"]["videos_per_class"])
        train_idx = video_subset_indices(train_full, per_class, seed)
        val_idx = video_subset_indices(val_full, per_class, seed)
        epochs, num_workers = 1, 0
        batch_size = args.batch_size if args.batch_size is not None else int(cfg["smoke"]["batch_size"])
    # Toujours passer par les indices : labels, vidéos et méthodes restent alignés
    train_ds, val_ds = Subset(train_full, train_idx), Subset(val_full, val_idx)
    train_labels = [train_full.labels[i] for i in train_idx]
    val_videos = [val_full.videos[i] for i in val_idx]
    val_methods = [val_full.methods[i] for i in val_idx]

    pin = device.type == "cuda"
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=pin, generator=generator, persistent_workers=num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers,
                            pin_memory=pin, persistent_workers=num_workers > 0)

    model = build_video_model(cfg).to(device)
    weights = class_weights_from_labels(train_labels).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["learning_rate"]),
                                  weight_decay=float(train_cfg["weight_decay"]))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_cfg = cfg["outputs"]
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else ROOT / out_cfg["checkpoint_dir"]
    log_dir = Path(args.log_dir) if args.log_dir else ROOT / out_cfg["log_dir"]
    if args.smoke:  # ne jamais écraser un vrai run avec un smoke test
        checkpoint_dir, log_dir = checkpoint_dir / "smoke", log_dir / "smoke"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / "best_video_cnn.pth"

    n_train_videos = len({train_full.videos[i] for i in train_idx})
    print(f"device={device} | amp={use_amp} | epochs={epochs} | batch={batch_size} | smoke={args.smoke}")
    print(f"train={len(train_ds)} images / {n_train_videos} vidéos | val={len(val_ds)} images / "
          f"{len(set(val_videos))} vidéos")
    print(f"poids de classe (REAL, FAKE) = {[round(w, 3) for w in weights.tolist()]}")
    run_info = {"config": cfg, "effective": {"epochs": epochs, "patience": patience, "batch_size": batch_size,
                "num_workers": num_workers, "device": str(device), "amp": use_amp, "smoke": args.smoke,
                "class_weights": weights.tolist(), "n_train_frames": len(train_ds),
                "n_val_frames": len(val_ds)}}
    (log_dir / "run_config.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    best_auc, patience_counter, history = -1.0, 0, []
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += images.size(0)
        train_loss, train_acc = running_loss / total, correct / total

        frame_probs, frame_labels, val_loss = predict_proba(model, val_loader, device, criterion)
        videos = aggregate_by_video(val_videos, frame_labels, val_methods, frame_probs)
        video_auc = safe_auc(videos["label"].to_numpy(), videos["prob_fake"].to_numpy())
        video_eer, _ = compute_eer(videos["label"].to_numpy(), videos["prob_fake"].to_numpy())
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_frame_loss": val_loss, "val_frame_auc": safe_auc(frame_labels, frame_probs),
                        "val_video_auc": video_auc, "val_video_eer": video_eer,
                        "seconds": time.time() - start})

        # AUC non calculable (une seule classe) : on garde au moins le 1er modèle
        improved = video_auc > best_auc or (epoch == 1 and np.isnan(video_auc))
        if improved:
            best_auc, patience_counter = video_auc, 0
            torch.save(model.state_dict(), best_path)
        else:
            patience_counter += 1
        pd.DataFrame(history).to_csv(log_dir / "history.csv", index=False)  # rien n'est perdu si Colab coupe

        print(f"epoch {epoch:02d}/{epochs:02d} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} | AUC vidéo {video_auc:.4f} EER vidéo {video_eer:.4f} | "
              f"{time.time() - start:.0f}s{' *' if improved else ''}")
        if patience_counter >= patience:
            print(f"Early stopping (AUC vidéo de val sans amélioration depuis {patience} epochs).")
            break

    print(f"Meilleure AUC vidéo (val) : {best_auc:.4f}")
    print(f"Modèle sauvegardé : {best_path}")
    print(f"Historique : {log_dir / 'history.csv'}")
    print("Étape suivante : evaluate_video.py --split val (choix du seuil), puis --split test.")


if __name__ == "__main__":
    main()
