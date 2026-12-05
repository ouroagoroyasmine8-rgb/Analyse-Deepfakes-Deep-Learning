from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Subset

from src.data.dataset import CifakeDataset
from src.data.transforms import build_transforms
from src.models.cnn import SimpleCNN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluation du CNN sur un split CIFAKE")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--fig-dir", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    return parser.parse_args()


def resolve_device(name: str | None) -> torch.device:
    if name is None or name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple:
    model.eval()
    all_probs = []
    all_labels = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)[:, 1]
        all_probs.append(probs.cpu())
        all_labels.append(labels.cpu())
    probs = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()
    return probs, labels


def plot_confusion(cm, split: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("Predit")
    ax.set_ylabel("Reel")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["REAL", "FAKE"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["REAL", "FAKE"])
    threshold = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )
    ax.set_title(f"Matrice de confusion ({split})")
    fig.colorbar(im)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = resolve_device(args.device or cfg["training"].get("device", "auto"))
    raw_dir = ROOT / cfg["data"]["raw_dir"]
    processed_dir = ROOT / cfg["data"]["processed_dir"]

    dataset = CifakeDataset(processed_dir / f"{args.split}.csv", raw_dir, build_transforms(train=False))
    indices = list(range(len(dataset))) if args.limit is None else list(range(min(args.limit, len(dataset))))
    filepaths = [dataset.filepaths[i] for i in indices]
    eval_dataset = dataset if args.limit is None else Subset(dataset, indices)

    loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = SimpleCNN(num_classes=int(cfg["model"]["num_classes"])).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)

    probs, labels = predict(model, loader, device)
    preds = (probs >= 0.5).astype(int)

    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", pos_label=1, zero_division=0
    )
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    roc = roc_auc_score(labels, probs) if len(set(labels.tolist())) > 1 else float("nan")

    print(f"split={args.split} | n={len(labels)} | device={device}")
    print(f"accuracy        : {acc:.4f}")
    print(f"precision (FAKE): {precision:.4f}")
    print(f"recall    (FAKE): {recall:.4f}")
    print(f"f1        (FAKE): {f1:.4f}")
    print(f"roc_auc         : {roc:.4f}")
    print("matrice de confusion [[TN FP] [FN TP]] :")
    print(cm)
    print(classification_report(labels, preds, target_names=["REAL", "FAKE"], digits=4, zero_division=0))

    fig_dir = Path(args.fig_dir) if args.fig_dir else ROOT / "outputs" / "figures"
    log_dir = Path(args.log_dir) if args.log_dir else ROOT / "outputs" / "logs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    plot_confusion(cm, args.split, fig_dir / "confusion_matrix.png")

    metrics = {
        "split": args.split,
        "n": int(len(labels)),
        "accuracy": float(acc),
        "precision_fake": float(precision),
        "recall_fake": float(recall),
        "f1_fake": float(f1),
        "roc_auc": float(roc),
        "confusion_matrix": cm.tolist(),
    }
    (log_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    pd.DataFrame(
        {
            "filepath": filepaths,
            "label": labels,
            "prob_fake": probs,
            "pred": preds,
        }
    ).to_csv(log_dir / f"predictions_{args.split}.csv", index=False)

    print(f"Metriques : {log_dir / 'metrics.json'}")
    print(f"Figure    : {fig_dir / 'confusion_matrix.png'}")
    print(f"Predictions: {log_dir / ('predictions_' + args.split + '.csv')}")


if __name__ == "__main__":
    main()
