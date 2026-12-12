"""Évaluation du CNN audio sur une partition ASVspoof 2019 LA.

Règle du seuil (jamais réglé sur eval) :
- --split dev  : calcule l'EER dev et son seuil, l'enregistre dans threshold_dev.json ;
- --split eval : relit ce seuil dev et l'applique tel quel (F1, matrice de confusion).
L'EER et le ROC-AUC ne dépendent d'aucun seuil : ils sont calculés sur la partition évaluée.

Sorties (noms distincts de la partie image, rien n'est écrasé) :
- <log_dir>/predictions_audio_<split>.csv  (filepath,label,prob_fake,pred,attack_id)
- <log_dir>/metrics_audio_<split>.json, <log_dir>/per_attack_eer_<split>.csv
- <fig_dir>/confusion_matrix_audio_<split>.png, <fig_dir>/roc_audio_<split>.png

Usage :
    python src/training/evaluate_audio.py --split dev
    python src/training/evaluate_audio.py --split eval
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Subset

from src.data.audio_dataset import AudioDataset, balanced_indices
from src.models.audio_cnn import build_audio_model
from src.utils.audio_metrics import compute_eer, plot_confusion, plot_roc, predict_proba, safe_auc

THRESHOLD_FILE = "threshold_dev.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Évaluation du CNN audio (ASVspoof 2019 LA)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "audio.yaml")
    parser.add_argument("--split", type=str, default="eval", choices=["train", "dev", "eval"])
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--threshold-file", type=Path, default=None,
                        help=f"seuil choisi sur dev (défaut : <log_dir>/{THRESHOLD_FILE})")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None, help="n'évaluer que les N premiers fichiers")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--fig-dir", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true", help="mini sous-ensemble équilibré, sorties dans smoke/")
    return parser.parse_args()


def resolve_device(name: str | None) -> torch.device:
    if name is None or name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def per_attack_eer(labels: np.ndarray, probs: np.ndarray, attacks: list[str]) -> pd.DataFrame:
    """EER de chaque attaque (ses FAKE) contre l'ensemble des REAL de la partition."""
    attacks_arr = np.asarray(attacks)
    real = labels == 0
    rows = []
    for attack in sorted(set(attacks_arr[labels == 1])):
        mask = real | (attacks_arr == attack)
        eer, _ = compute_eer(labels[mask], probs[mask])
        rows.append({"attack_id": attack, "n_fake": int((attacks_arr == attack).sum()), "eer": eer})
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["project"]["seed"])
    device = resolve_device(args.device or cfg["training"].get("device", "auto"))
    data_cfg, out_cfg = cfg["data"], cfg["outputs"]
    raw_dir = ROOT / data_cfg["raw_dir"]
    processed_dir = ROOT / data_cfg["processed_dir"]
    num_workers = args.num_workers if args.num_workers is not None else int(data_cfg["num_workers"])

    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else ROOT / out_cfg["checkpoint_dir"]
    log_dir = Path(args.log_dir) if args.log_dir else ROOT / out_cfg["log_dir"]
    fig_dir = Path(args.fig_dir) if args.fig_dir else ROOT / out_cfg["fig_dir"]
    if args.smoke:
        checkpoint_dir, log_dir, fig_dir = checkpoint_dir / "smoke", log_dir / "smoke", fig_dir / "smoke"
        num_workers = 0
    log_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.checkpoint) if args.checkpoint else checkpoint_dir / "best_audio_cnn.pth"
    threshold_path = Path(args.threshold_file) if args.threshold_file else log_dir / THRESHOLD_FILE

    # Pour eval/train, le seuil dev doit exister AVANT de lancer l'inférence
    threshold_info = None
    if args.split != "dev":
        if not threshold_path.is_file():
            raise FileNotFoundError(
                f"Seuil dev introuvable ({threshold_path}). Lancer d'abord : "
                f"python src/training/evaluate_audio.py --split dev"
                + (" --smoke" if args.smoke else "")
            )
        threshold_info = json.loads(threshold_path.read_text(encoding="utf-8"))
        if threshold_info.get("subset") and not (args.smoke or args.limit):
            raise RuntimeError(
                f"{threshold_path} a été calculé sur un sous-ensemble de dev "
                f"(n={threshold_info.get('n')}) : relancer --split dev sans --limit."
            )
        if Path(threshold_info.get("checkpoint", "")).name != checkpoint.name:
            print(f"ATTENTION : seuil calculé avec {threshold_info.get('checkpoint')}, "
                  f"évaluation avec {checkpoint}")

    dataset = AudioDataset(processed_dir / f"{args.split}.csv", raw_dir, train=False,
                           sample_rate=int(data_cfg["sample_rate"]),
                           clip_seconds=float(data_cfg["clip_seconds"]))
    if args.smoke:
        indices = balanced_indices(dataset.labels, int(cfg["smoke"]["dev_per_class"]), seed)
    elif args.limit is not None:
        indices = list(range(min(args.limit, len(dataset))))
    else:
        indices = list(range(len(dataset)))
    subset = len(indices) < len(dataset)
    # Toujours passer par `indices` : filepaths, attaques et labels restent alignés
    # même si `indices` est une permutation de toute la partition
    eval_ds = Subset(dataset, indices)
    filepaths = [dataset.filepaths[i] for i in indices]
    attacks = [dataset.attack_ids[i] for i in indices] if dataset.attack_ids else ["?"] * len(indices)

    loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == "cuda")
    model = build_audio_model(cfg).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))

    probs, labels, _ = predict_proba(model, loader, device)
    eer, eer_threshold = compute_eer(labels, probs)
    auc = safe_auc(labels, probs)

    if args.split == "dev":
        threshold = eer_threshold
        threshold_info = {"threshold": threshold, "eer_dev": eer, "n": int(len(labels)),
                          "subset": subset, "checkpoint": str(checkpoint)}
        threshold_path.write_text(json.dumps(threshold_info, indent=2), encoding="utf-8")
        print(f"Seuil choisi sur dev (point EER) : {threshold:.6f} -> {threshold_path}")
    else:
        threshold = float(threshold_info["threshold"])
        print(f"Seuil dev réutilisé (non réglé sur {args.split}) : {threshold:.6f}")

    preds = (probs >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", pos_label=1, zero_division=0)
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    metrics = {
        "split": args.split,
        "n": int(len(labels)),
        "n_real": int((labels == 0).sum()),
        "n_fake": int((labels == 1).sum()),
        "subset": subset,
        "eer": eer,
        "roc_auc": auc,
        "threshold": threshold,
        "threshold_source": "dev",
        "accuracy": float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "precision_fake": float(precision),
        "recall_fake": float(recall),
        "f1_fake": float(f1),
        "fpr_at_threshold": float(fp / max(fp + tn, 1)),  # REAL classés FAKE
        "fnr_at_threshold": float(fn / max(fn + tp, 1)),  # FAKE classés REAL
        "confusion_matrix": cm.tolist(),
        "checkpoint": str(checkpoint),
    }

    print(f"split={args.split} | n={metrics['n']} (REAL={metrics['n_real']}, FAKE={metrics['n_fake']}) | device={device}")
    print(f"EER             : {eer:.4f}  ({eer:.2%})")
    print(f"ROC-AUC         : {auc:.4f}")
    print(f"F1 (FAKE)       : {f1:.4f} | précision {precision:.4f} | rappel {recall:.4f}")
    print(f"balanced acc.   : {metrics['balanced_accuracy']:.4f}")
    print("matrice de confusion [[TN FP] [FN TP]] :")
    print(cm)

    attack_table = per_attack_eer(labels, probs, attacks)
    if not attack_table.empty:
        print("EER par attaque :")
        print(attack_table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        attack_table.to_csv(log_dir / f"per_attack_eer_{args.split}.csv", index=False)

    plot_confusion(cm, f"Matrice de confusion audio ({args.split}, seuil dev)",
                   fig_dir / f"confusion_matrix_audio_{args.split}.png")
    plot_roc(labels, probs, eer, f"ROC audio ({args.split})", fig_dir / f"roc_audio_{args.split}.png")
    (log_dir / f"metrics_audio_{args.split}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    # Format commun du projet : filepath,label,prob_fake (+ pred, attack_id)
    pd.DataFrame({"filepath": filepaths, "label": labels, "prob_fake": probs, "pred": preds,
                  "attack_id": attacks}).to_csv(log_dir / f"predictions_audio_{args.split}.csv", index=False)

    print(f"Métriques   : {log_dir / f'metrics_audio_{args.split}.json'}")
    print(f"Prédictions : {log_dir / f'predictions_audio_{args.split}.csv'}")
    print(f"Figures     : {fig_dir}")


if __name__ == "__main__":
    main()
