"""Évaluation du classifieur vidéo sur une partition FaceForensics++, au niveau vidéo.

Score d'une vidéo = moyenne des prob_fake de ses visages.
Règle du seuil (jamais réglé sur test) :
- --split val  : calcule l'EER vidéo de val et son seuil -> threshold_val.json ;
- --split test : relit ce seuil et l'applique tel quel (F1, matrice de confusion).
ROC-AUC et EER ne dépendent d'aucun seuil.

Sorties (noms distincts des parties image et audio) :
- <log_dir>/predictions_video_<split>.csv         (filepath,label,prob_fake,pred,method,n_frames)
- <log_dir>/predictions_video_frames_<split>.csv  (une ligne par visage)
- <log_dir>/metrics_video_<split>.json, <log_dir>/per_method_video_<split>.csv
- <fig_dir>/confusion_matrix_video_<split>.png, <fig_dir>/roc_video_<split>.png

Usage :
    python src/training/evaluate_video.py --split val
    python src/training/evaluate_video.py --split test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Subset

from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD, build_transforms
from src.data.video_dataset import FrameDataset, aggregate_by_video, video_subset_indices
from src.models.video_cnn import build_video_model
from src.utils.audio_metrics import compute_eer, plot_confusion, plot_roc, predict_proba, safe_auc

THRESHOLD_FILE = "threshold_val.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Évaluation du classifieur vidéo (FaceForensics++)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "video.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--threshold-file", type=Path, default=None,
                        help=f"seuil choisi sur val (défaut : <log_dir>/{THRESHOLD_FILE})")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--fig-dir", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true", help="quelques vidéos, sorties dans smoke/")
    return parser.parse_args()


def resolve_device(name: str | None) -> torch.device:
    if name is None or name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def per_method_scores(videos: pd.DataFrame) -> pd.DataFrame:
    """AUC et EER de chaque méthode (ses vidéos FAKE) contre toutes les vidéos REAL."""
    real = videos[videos["label"] == 0]
    rows = []
    for method in sorted(videos.loc[videos["label"] == 1, "method"].unique()):
        part = pd.concat([real, videos[videos["method"] == method]])
        y, p = part["label"].to_numpy(), part["prob_fake"].to_numpy()
        rows.append({"method": method, "n_fake_videos": int((part["label"] == 1).sum()),
                     "auc": safe_auc(y, p), "eer": compute_eer(y, p)[0]})
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["project"]["seed"])
    device = resolve_device(args.device or cfg["training"].get("device", "auto"))
    data_cfg, out_cfg = cfg["data"], cfg["outputs"]
    interim_dir = ROOT / data_cfg["interim_dir"]
    num_workers = args.num_workers if args.num_workers is not None else int(data_cfg["num_workers"])

    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else ROOT / out_cfg["checkpoint_dir"]
    log_dir = Path(args.log_dir) if args.log_dir else ROOT / out_cfg["log_dir"]
    fig_dir = Path(args.fig_dir) if args.fig_dir else ROOT / out_cfg["fig_dir"]
    if args.smoke:
        checkpoint_dir, log_dir, fig_dir = checkpoint_dir / "smoke", log_dir / "smoke", fig_dir / "smoke"
        num_workers = 0
    log_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.checkpoint) if args.checkpoint else checkpoint_dir / "best_video_cnn.pth"
    threshold_path = Path(args.threshold_file) if args.threshold_file else log_dir / THRESHOLD_FILE

    # Pour test/train, le seuil de val doit exister AVANT l'inférence
    threshold_info = None
    if args.split != "val":
        if not threshold_path.is_file():
            raise FileNotFoundError(
                f"Seuil val introuvable ({threshold_path}). Lancer d'abord : "
                f"python src/training/evaluate_video.py --split val" + (" --smoke" if args.smoke else ""))
        threshold_info = json.loads(threshold_path.read_text(encoding="utf-8"))
        if threshold_info.get("subset") and not args.smoke:
            raise RuntimeError(f"{threshold_path} vient d'un sous-ensemble de val : relancer --split val.")
        if Path(threshold_info.get("checkpoint", "")).name != checkpoint.name:
            print(f"ATTENTION : seuil calculé avec {threshold_info.get('checkpoint')}, évaluation avec {checkpoint}")

    dataset = FrameDataset(interim_dir / f"frames_{args.split}.csv", interim_dir,
                           build_transforms(train=False, mean=IMAGENET_MEAN, std=IMAGENET_STD))
    if args.smoke:
        indices = video_subset_indices(dataset, int(cfg["smoke"]["videos_per_class"]), seed)
    else:
        indices = list(range(len(dataset)))
    subset = len(indices) < len(dataset)
    # Toujours passer par `indices` : chemins, vidéos et labels restent alignés
    loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == "cuda")

    model = build_video_model(cfg, pretrained=False).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    frame_probs, frame_labels, _ = predict_proba(model, loader, device)

    frame_videos = [dataset.videos[i] for i in indices]
    frame_methods = [dataset.methods[i] for i in indices]
    videos = aggregate_by_video(frame_videos, frame_labels, frame_methods, frame_probs)
    y, p = videos["label"].to_numpy(), videos["prob_fake"].to_numpy()
    eer, eer_threshold = compute_eer(y, p)
    auc = safe_auc(y, p)

    if args.split == "val":
        threshold = eer_threshold
        threshold_info = {"threshold": threshold, "eer_val": eer, "n_videos": int(len(videos)),
                          "subset": subset, "checkpoint": str(checkpoint)}
        threshold_path.write_text(json.dumps(threshold_info, indent=2), encoding="utf-8")
        print(f"Seuil choisi sur val (point EER vidéo) : {threshold:.6f} -> {threshold_path}")
    else:
        threshold = float(threshold_info["threshold"])
        print(f"Seuil val réutilisé (non réglé sur {args.split}) : {threshold:.6f}")

    videos["pred"] = (p >= threshold).astype(int)
    preds = videos["pred"].to_numpy()
    precision, recall, f1, _ = precision_recall_fscore_support(y, preds, average="binary", pos_label=1,
                                                               zero_division=0)
    cm = confusion_matrix(y, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    metrics = {
        "split": args.split, "level": "video",
        "n_videos": int(len(videos)), "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
        "n_frames": int(len(frame_probs)), "subset": subset,
        "roc_auc": auc, "eer": eer, "threshold": threshold, "threshold_source": "val",
        "accuracy": float(accuracy_score(y, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y, preds)),
        "precision_fake": float(precision), "recall_fake": float(recall), "f1_fake": float(f1),
        "fpr_at_threshold": float(fp / max(fp + tn, 1)), "fnr_at_threshold": float(fn / max(fn + tp, 1)),
        "frame_level_auc": safe_auc(frame_labels, frame_probs),
        "confusion_matrix": cm.tolist(), "checkpoint": str(checkpoint),
    }

    print(f"split={args.split} | {metrics['n_videos']} vidéos (REAL={metrics['n_real']}, "
          f"FAKE={metrics['n_fake']}) | {metrics['n_frames']} images | device={device}")
    print(f"ROC-AUC vidéo   : {auc:.4f}   (par image : {metrics['frame_level_auc']:.4f})")
    print(f"EER vidéo       : {eer:.4f}  ({eer:.2%})")
    print(f"F1 (FAKE)       : {f1:.4f} | précision {precision:.4f} | rappel {recall:.4f}")
    print(f"balanced acc.   : {metrics['balanced_accuracy']:.4f}")
    print("matrice de confusion vidéo [[TN FP] [FN TP]] :")
    print(cm)

    method_table = per_method_scores(videos)
    if not method_table.empty:
        print("Par méthode (contre toutes les vidéos REAL) :")
        print(method_table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        method_table.to_csv(log_dir / f"per_method_video_{args.split}.csv", index=False)

    plot_confusion(cm, f"Matrice de confusion vidéo ({args.split}, seuil val)",
                   fig_dir / f"confusion_matrix_video_{args.split}.png")
    plot_roc(y, p, eer, f"ROC vidéo ({args.split})", fig_dir / f"roc_video_{args.split}.png")
    (log_dir / f"metrics_video_{args.split}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    # Format commun du projet : filepath,label,prob_fake (+ pred, method, n_frames)
    videos[["filepath", "label", "prob_fake", "pred", "method", "n_frames"]].to_csv(
        log_dir / f"predictions_video_{args.split}.csv", index=False)
    pd.DataFrame({"filepath": [dataset.filepaths[i] for i in indices], "label": frame_labels,
                  "prob_fake": frame_probs, "video": frame_videos}).to_csv(
        log_dir / f"predictions_video_frames_{args.split}.csv", index=False)

    print(f"Métriques   : {log_dir / f'metrics_video_{args.split}.json'}")
    print(f"Prédictions : {log_dir / f'predictions_video_{args.split}.csv'}")
    print(f"Figures     : {fig_dir}")


if __name__ == "__main__":
    main()
