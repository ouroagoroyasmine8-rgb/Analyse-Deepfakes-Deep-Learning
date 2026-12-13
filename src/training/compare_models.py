"""Compare deux modèles image sur les mêmes images de test, par source et par générateur.

- modèle A : Tiny-GenImage seul (outputs/checkpoints/genimage)
- modèle B : jeu combiné      (outputs/checkpoints/mix)

Chaque modèle garde SON seuil, choisi sur SA validation (threshold_val.json).
Les tests sont ceux de data/processed/mix/test.csv (GenImage test + Defactify validation + Unsplash 10 %),
plus une petite liste de photos réelles prises hors des jeux de données (--outside).

    D:/envs/deepfake-gpu/Scripts/python.exe src/training/compare_models.py --outside liste.txt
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
import timm
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader

from src.data.genimage_dataset import GenImageDataset, build_genimage_transforms, uniformise
from src.training.train_genimage import predict

MODELS = {"genimage": "configs/genimage.yaml", "mix": "configs/mix.yaml"}


def load(name: str):
    cfg = yaml.safe_load((ROOT / MODELS[name]).read_text(encoding="utf-8"))
    net = timm.create_model(cfg["model"]["name"], pretrained=False, num_classes=2)
    ckpt = ROOT / cfg["outputs"]["checkpoint_dir"] / f"best_vit_genimage.pth"
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    thr = json.loads((ROOT / cfg["outputs"]["log_dir"] / "threshold_val.json").read_text(encoding="utf-8"))["threshold"]
    return cfg, net, float(thr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outside", type=Path, default=None, help="fichier texte : un chemin de photo réelle par ligne")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_csv = ROOT / "data" / "processed" / "mix" / "test.csv"
    out_dir = ROOT / "outputs" / "logs" / "mix"
    out_dir.mkdir(parents=True, exist_ok=True)
    outside = [l.strip() for l in args.outside.read_text(encoding="utf-8").splitlines() if l.strip()] if args.outside else []

    tables, outside_rows = [], []
    for name in MODELS:
        cfg, net, thr = load(name)
        net.to(device)
        tf = build_genimage_transforms(False, cfg, net.pretrained_cfg["mean"], net.pretrained_cfg["std"])
        ds = GenImageDataset(test_csv, ROOT / "data" / "raw", tf)
        probs, labels = predict(net, DataLoader(ds, batch_size=96, num_workers=4), device, device.type == "cuda")
        frame = pd.DataFrame({"generator": ds.generators, "label": labels, "prob": probs})
        frame["correct"] = (frame.prob >= thr).astype(int) == frame.label
        # Probabilités gardées pour tracer les courbes ROC « avant / après » sur les mêmes images
        frame.to_csv(out_dir / f"comparaison_predictions_{name}.csv", index=False)
        per =frame.groupby("generator").correct.mean().rename(name)
        tables.append(per)
        print(f"{name}: seuil {thr:.3f} | accuracy globale {frame.correct.mean():.4f}", flush=True)
        net.eval()
        for path in outside:
            with torch.no_grad():
                x = tf(uniformise(Image.open(path), int(cfg["data"]["stored_size"]))).unsqueeze(0).to(device)
                p = float(torch.softmax(net(x).float(), 1)[0, 1])
            outside_rows.append({"model": name, "photo": Path(path).name, "prob_fake": p, "classée": "FAKE" if p >= thr else "REAL"})

    table = pd.concat(tables, axis=1)
    table.to_csv(out_dir / "comparaison_par_generateur.csv")
    print(table.round(3).to_string())
    if outside_rows:
        o = pd.DataFrame(outside_rows).pivot(index="photo", columns="model", values=["prob_fake", "classée"])
        o.to_csv(out_dir / "comparaison_photos_hors_jeu.csv")
        print(o.to_string())


if __name__ == "__main__":
    main()
