"""Métriques et utilitaires partagés par train_audio.py et evaluate_audio.py.

Convention : classe positive = FAKE (1), score = prob_fake.
- EER (Equal Error Rate) : point où taux de faux positifs (REAL classé FAKE)
  = taux de faux négatifs (FAKE classé REAL). Plus bas = meilleur.
- Le seuil associé à l'EER est choisi sur dev, puis réutilisé tel quel sur eval.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader


def compute_eer(labels: np.ndarray, prob_fake: np.ndarray) -> tuple[float, float]:
    """Renvoie (eer, seuil) ; prédire FAKE si prob_fake >= seuil."""
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return float("nan"), float("nan")
    fpr, tpr, thresholds = roc_curve(labels, prob_fake, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    # Le premier seuil renvoyé par roc_curve vaut +inf : on le borne à 1
    threshold = float(min(thresholds[idx], 1.0))
    return eer, threshold


def safe_auc(labels: np.ndarray, prob_fake: np.ndarray) -> float:
    return float(roc_auc_score(labels, prob_fake)) if len(np.unique(labels)) > 1 else float("nan")


@torch.no_grad()
def predict_proba(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: torch.nn.Module | None = None,
    max_batches: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Renvoie (prob_fake, labels, loss moyenne) sur un DataLoader non mélangé."""
    model.eval()
    probs, labels = [], []
    total_loss, total = 0.0, 0
    for batch_idx, (waves, targets) in enumerate(loader):
        waves = waves.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(waves)
        if criterion is not None:
            total_loss += criterion(logits, targets).item() * waves.size(0)
        total += waves.size(0)
        # float64 : limite la saturation des probabilités à exactement 1.0,
        # qui créerait des ex aequo et fausserait l'EER
        probs.append(torch.softmax(logits.double(), dim=1)[:, 1].cpu())
        labels.append(targets.cpu())
        if max_batches is not None and batch_idx + 1 >= max_batches:
            break
    mean_loss = total_loss / total if criterion is not None and total else float("nan")
    return torch.cat(probs).numpy(), torch.cat(labels).numpy(), mean_loss


def plot_confusion(cm: np.ndarray, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["REAL", "FAKE"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["REAL", "FAKE"])
    limit = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > limit else "black")
    ax.set_title(title)
    fig.colorbar(im)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_roc(labels: np.ndarray, prob_fake: np.ndarray, eer: float, title: str, out_path: Path) -> None:
    fpr, tpr, _ = roc_curve(labels, prob_fake, pos_label=1)
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.plot(fpr, tpr, label=f"AUC={safe_auc(labels, prob_fake):.4f} | EER={eer:.2%}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.plot([0, 1], [1, 0], linestyle=":", color="lightgray")  # droite FPR = FNR
    ax.set_xlabel("Taux de faux positifs (REAL -> FAKE)")
    ax.set_ylabel("Taux de vrais positifs (FAKE détectés)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
