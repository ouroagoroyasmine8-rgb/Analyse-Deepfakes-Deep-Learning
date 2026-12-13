"""Évaluation du ViT Tiny-GenImage.

1. Seuil choisi sur la VALIDATION (maximise l'accuracy équilibrée, critère de Youden).
2. Ce seuil est appliqué tel quel au TEST (7 000 images jamais vues) : accuracy, AUC, F1,
   matrice de confusion, ROC, et taux de détection par générateur.

En deux étapes, car dans l'environnement GPU une DLL de scikit-learn est bloquée par Windows :
    D:/envs/deepfake-gpu/Scripts/python.exe src/training/evaluate_genimage.py --stage predict   # GPU
    python src/training/evaluate_genimage.py --stage metrics                                  # sklearn
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml


def youden_threshold(labels: np.ndarray, probs: np.ndarray) -> float:
    from sklearn.metrics import roc_curve

    fpr, tpr, thr = roc_curve(labels, probs)
    best = int(np.argmax(tpr - fpr))
    return float(min(max(thr[best], 0.0), 1.0))


def metrics_at(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

    pred = (probs >= threshold).astype(int)
    return {"threshold": threshold, "n": int(len(labels)),
            "accuracy": accuracy_score(labels, pred),
            "balanced_accuracy": float((recall_score(labels, pred) + recall_score(1 - labels, 1 - pred)) / 2),
            "precision": precision_score(labels, pred, zero_division=0),
            "recall": recall_score(labels, pred, zero_division=0),
            "f1": f1_score(labels, pred, zero_division=0),
            "roc_auc": roc_auc_score(labels, probs),
            "accuracy_at_0.5": accuracy_score(labels, (probs >= 0.5).astype(int))}


def stage_predict(cfg: dict, log_dir: Path) -> None:
    """Probabilités FAKE sur val et test avec le meilleur checkpoint (GPU si disponible)."""
    import torch
    from torch.utils.data import DataLoader

    from src.data.genimage_dataset import GenImageDataset, build_genimage_transforms
    from src.training.train_genimage import build_model, predict

    ckpt = ROOT / cfg["outputs"]["checkpoint_dir"] / "best_vit_genimage.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.to(device)
    tf = build_genimage_transforms(False, cfg, model.pretrained_cfg["mean"], model.pretrained_cfg["std"])
    raw, processed = ROOT / cfg["data"]["raw_dir"], ROOT / cfg["data"]["processed_dir"]
    for split in ("val", "test"):
        ds = GenImageDataset(processed / f"{split}.csv", raw, tf)
        loader = DataLoader(ds, batch_size=96, num_workers=int(cfg["data"]["num_workers"]))
        probs, labels = predict(model, loader, device, device.type == "cuda")
        pd.DataFrame({"filepath": ds.filepaths, "label": labels, "prob_fake": probs,
                      "generator": ds.generators}).to_csv(log_dir / f"predictions_{split}.csv", index=False)
        print(f"{split} : {len(ds)} prédictions écrites", flush=True)


def stage_metrics(cfg: dict, log_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve

    fig_dir = ROOT / cfg["outputs"]["figure_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    val = pd.read_csv(log_dir / "predictions_val.csv")
    test = pd.read_csv(log_dir / "predictions_test.csv")
    threshold = youden_threshold(val.label.values, val.prob_fake.values)
    (log_dir / "threshold_val.json").write_text(json.dumps({"threshold": threshold, "chosen_on": "val"}, indent=2),
                                                encoding="utf-8")
    print(f"Seuil choisi sur val : {threshold:.4f}")

    for split, frame in (("val", val), ("test", test)):
        y, p = frame.label.values, frame.prob_fake.values
        m = metrics_at(y, p, threshold)
        (log_dir / f"metrics_{split}.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        print(f"[{split}] " + " | ".join(f"{k} {v:.4f}" for k, v in m.items() if isinstance(v, float)))

        # Par générateur : pour Real = images bien reconnues réelles, sinon = faux détectés
        pred = (p >= threshold).astype(int)
        per = (frame.assign(correct=(pred == y))
               .groupby("generator").agg(n=("correct", "size"), taux_correct=("correct", "mean"),
                                         prob_fake_moy=("prob_fake", "mean")).reset_index())
        per.to_csv(log_dir / f"per_generator_{split}.csv", index=False)
        print(per.to_string(index=False))

        if split == "test":
            fig, ax = plt.subplots(figsize=(5, 4.5))
            ConfusionMatrixDisplay(confusion_matrix(y, pred), display_labels=["REAL", "FAKE"]).plot(
                ax=ax, cmap="Blues", colorbar=False, values_format="d")
            ax.set_title(f"Tiny-GenImage test (seuil {threshold:.2f})")
            fig.tight_layout()
            fig.savefig(fig_dir / "confusion_matrix_genimage_test.png", dpi=160)
            plt.close(fig)
            fpr, tpr, _ = roc_curve(y, p)
            fig, ax = plt.subplots(figsize=(5, 4.5))
            ax.plot(fpr, tpr, lw=2, label=f"AUC = {m['roc_auc']:.3f}")
            ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
            ax.set_xlabel("Taux de faux positifs")
            ax.set_ylabel("Taux de vrais positifs")
            ax.legend(loc="lower right")
            ax.set_title("ROC – Tiny-GenImage test")
            fig.tight_layout()
            fig.savefig(fig_dir / "roc_genimage_test.png", dpi=160)
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation du ViT Tiny-GenImage")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "genimage.yaml")
    parser.add_argument("--stage", choices=["predict", "metrics", "all"], default="all")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    log_dir = ROOT / cfg["outputs"]["log_dir"]
    log_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("predict", "all"):
        stage_predict(cfg, log_dir)
    if args.stage in ("metrics", "all"):
        stage_metrics(cfg, log_dir)


if __name__ == "__main__":
    main()
