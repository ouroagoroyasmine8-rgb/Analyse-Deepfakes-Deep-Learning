from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import CifakeDataset
from src.data.transforms import build_transforms


def main() -> None:
    with (ROOT / "configs" / "config.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = ROOT / cfg["data"]["raw_dir"]
    processed_dir = ROOT / cfg["data"]["processed_dir"]
    batch_size = int(cfg["training"]["batch_size"])

    train_ds = CifakeDataset(processed_dir / "train.csv", raw_dir, build_transforms(train=True))
    val_ds = CifakeDataset(processed_dir / "val.csv", raw_dir, build_transforms(train=False))

    print(f"Dataset train: {len(train_ds)} | val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    images, labels = next(iter(train_loader))
    print(f"images : shape={tuple(images.shape)} dtype={images.dtype}")
    print(f"labels : shape={tuple(labels.shape)} dtype={labels.dtype}")
    print(f"pixels : min={images.min().item():.3f} max={images.max().item():.3f}")
    counts = torch.bincount(labels, minlength=2).tolist()
    print(f"batch  : REAL={counts[0]} FAKE={counts[1]}")

    assert images.shape == (batch_size, 3, 32, 32), "forme inattendue"
    assert images.dtype == torch.float32, "dtype images inattendu"
    assert labels.dtype == torch.int64, "dtype labels inattendu"
    assert -1.01 <= images.min().item() and images.max().item() <= 1.01, "valeurs hors [-1,1]"

    val_images, val_labels = next(iter(val_loader))
    print(
        f"val    : shape={tuple(val_images.shape)} "
        f"REAL={int((val_labels == 0).sum())} FAKE={int((val_labels == 1).sum())}"
    )

    mean = torch.tensor((0.5, 0.5, 0.5)).view(3, 1, 1)
    std = torch.tensor((0.5, 0.5, 0.5)).view(3, 1, 1)
    n = min(16, images.shape[0])
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.5))
    for i, ax in enumerate(axes.ravel()):
        if i >= n:
            ax.axis("off")
            continue
        img = (images[i] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.set_title("REAL" if labels[i].item() == 0 else "FAKE", fontsize=9)
        ax.axis("off")
    fig.suptitle("Un batch d'entrainement (apres transforms)")
    fig.tight_layout()
    out = ROOT / "outputs" / "figures" / "batch_sample.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"Figure sauvegardee: {out}")
    print("Sanity check OK")


if __name__ == "__main__":
    main()
