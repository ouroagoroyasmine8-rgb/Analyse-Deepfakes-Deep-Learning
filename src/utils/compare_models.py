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
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def load_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"filepath", "label", "prob_fake"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} : colonnes manquantes {missing}")
    return df


def compute_metrics(y, probs) -> dict:
    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(y, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, preds, average="binary", pos_label=1, zero_division=0
    )
    auc = roc_auc_score(y, probs)
    return {
        "accuracy": float(acc),
        "precision_fake": float(precision),
        "recall_fake": float(recall),
        "f1_fake": float(f1),
        "roc_auc": float(auc),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Comparer les predictions CNN et ViT")
    parser.add_argument("--cnn", type=Path, required=True)
    parser.add_argument("--vit", type=Path, required=True)
    parser.add_argument("--fig-dir", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cnn = load_predictions(args.cnn)
    vit = load_predictions(args.vit)

    merged = (
        cnn[["filepath", "label", "prob_fake"]]
        .rename(columns={"prob_fake": "prob_cnn"})
        .merge(
            vit[["filepath", "prob_fake"]].rename(columns={"prob_fake": "prob_vit"}),
            on="filepath",
            how="inner",
        )
    )

    n_cnn, n_vit, n_common = len(cnn), len(vit), len(merged)
    print(f"CNN: {n_cnn} images | ViT: {n_vit} images | communes: {n_common}")
    if n_common != n_cnn or n_common != n_vit:
        print("ATTENTION : les deux modeles n'ont pas evalue exactement les memes fichiers -> comparaison partielle")

    y = merged["label"].to_numpy()
    p_cnn = merged["prob_cnn"].to_numpy()
    p_vit = merged["prob_vit"].to_numpy()

    metrics_cnn = compute_metrics(y, p_cnn)
    metrics_vit = compute_metrics(y, p_vit)

    table = pd.DataFrame({"CNN": metrics_cnn, "ViT": metrics_vit})
    print(table.round(4).to_string())

    fig_dir = Path(args.fig_dir) if args.fig_dir else ROOT / "outputs" / "figures"
    log_dir = Path(args.log_dir) if args.log_dir else ROOT / "outputs" / "logs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    for name, probs in (("CNN", p_cnn), ("ViT", p_vit)):
        fpr, tpr, _ = roc_curve(y, probs)
        auc = roc_auc_score(y, probs)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs")
    ax.set_title("Courbes ROC — CNN vs ViT")
    ax.legend(loc="lower right")
    fig.savefig(fig_dir / "roc_cnn_vs_vit.png", bbox_inches="tight")
    plt.close(fig)

    table.to_csv(log_dir / "comparison_cnn_vs_vit.csv")
    (log_dir / "comparison_cnn_vs_vit.json").write_text(
        json.dumps({"n_common": int(n_common), "CNN": metrics_cnn, "ViT": metrics_vit}, indent=2),
        encoding="utf-8",
    )
    print(f"Tableau : {log_dir / 'comparison_cnn_vs_vit.csv'}")
    print(f"Figure  : {fig_dir / 'roc_cnn_vs_vit.png'}")


if __name__ == "__main__":
    main()
