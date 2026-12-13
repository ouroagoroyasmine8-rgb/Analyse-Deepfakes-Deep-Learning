"""Test de robustesse commun au CNN et au ViT (CIFAKE).

Chaque image 32x32 du test est abimee AVANT d'entrer dans le modele, de la
meme facon pour les deux modeles (memes perturbations, memes niveaux, meme
graine). Le modele voit donc exactement les memes pixels : seule sa facon de
les traiter change (le ViT les agrandit ensuite en 224x224 lui-meme).

Perturbations (niveau 0 = image propre) :
    jpeg      : recompression JPEG, qualite 90 -> 10
    flou      : flou gaussien, sigma 0,5 -> 2 pixels
    bruit     : bruit gaussien, ecart-type 0,02 -> 0,20 (pixels dans [0, 1])
    reduction : image reduite (x0,75 -> x0,25) puis remise en 32x32
"""
from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

# Protocole commun : ne pas modifier si on veut comparer CNN et ViT.
PERTURBATIONS: dict[str, list[float]] = {
    "jpeg": [90, 70, 50, 30, 10],
    "flou": [0.5, 1.0, 1.5, 2.0],
    "bruit": [0.02, 0.05, 0.10, 0.20],
    "reduction": [0.75, 0.5, 0.25],
}
LEVEL_NAMES = {"jpeg": "qualite JPEG", "flou": "sigma du flou (px)",
               "bruit": "ecart-type du bruit", "reduction": "facteur de reduction"}


def perturb(img: Image.Image, kind: str, level: float, seed: int = 0) -> torch.Tensor:
    """Applique une perturbation a une image PIL et renvoie un tenseur [0, 1] (3, H, W)."""
    img = img.convert("RGB")
    if kind == "propre":
        return TF.to_tensor(img)
    if kind == "jpeg":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(level))
        buf.seek(0)
        return TF.to_tensor(Image.open(buf).convert("RGB"))
    if kind == "flou":
        k = 2 * math.ceil(3 * level) + 1
        return TF.gaussian_blur(TF.to_tensor(img), kernel_size=[k, k], sigma=[level, level])
    if kind == "bruit":
        x = TF.to_tensor(img)
        g = torch.Generator().manual_seed(seed)
        return (x + level * torch.randn(x.shape, generator=g)).clamp(0, 1)
    if kind == "reduction":
        w, h = img.size
        small = img.resize((max(1, round(w * level)), max(1, round(h * level))), Image.BICUBIC)
        return TF.to_tensor(small.resize((w, h), Image.BICUBIC))
    raise ValueError(f"perturbation inconnue : {kind}")


class PerturbedDataset(Dataset):
    """Le split de test (meme CSV que l'evaluation propre), abime a la volee."""

    def __init__(self, csv_path, raw_dir, kind, level, mean=(0.5,) * 3, std=(0.5,) * 3, seed=42, indices=None):
        frame = pd.read_csv(csv_path)
        if indices is not None:
            frame = frame.iloc[list(indices)]
        self.filepaths = frame["filepath"].tolist()
        self.labels = frame["label"].tolist()
        self.ids = frame.index.tolist()          # index d'origine -> meme bruit pour les 2 modeles
        self.raw_dir, self.kind, self.level = Path(raw_dir), kind, level
        self.mean, self.std, self.seed = list(mean), list(std), seed

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, i):
        img = Image.open(self.raw_dir / self.filepaths[i])
        x = perturb(img, self.kind, self.level, seed=self.seed * 1_000_003 + self.ids[i])
        return TF.normalize(x, self.mean, self.std), torch.tensor(self.labels[i], dtype=torch.long)


def all_conditions() -> list[tuple[str, float, int]]:
    """(perturbation, niveau, severite) ; severite 0 = image propre."""
    conds = [("propre", 0, 0)]
    for kind, levels in PERTURBATIONS.items():
        conds += [(kind, lvl, s) for s, lvl in enumerate(levels, start=1)]
    return conds


@torch.no_grad()
def predict_probs(model, loader, device, amp=True):
    model.eval()
    probs, labels = [], []
    use_amp = amp and device.type == "cuda"
    for x, y in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def evaluate_robustness(model, model_name, test_csv, raw_dir, device, mean=(0.5,) * 3, std=(0.5,) * 3,
                        batch_size=256, num_workers=2, n_images=None, seed=42, amp=True, verbose=True):
    """Evalue un modele sur toutes les conditions. Renvoie un DataFrame (une ligne par condition)."""
    indices = None
    if n_images:
        frame = pd.read_csv(test_csv)
        # sous-echantillon equilibre REAL/FAKE, le meme pour tous les modeles
        indices = sorted(frame.groupby("label", group_keys=False)
                         .apply(lambda d: d.sample(n_images // 2, random_state=seed)).index)
    rows = []
    for kind, level, severity in all_conditions():
        ds = PerturbedDataset(test_csv, raw_dir, kind, level, mean, std, seed, indices)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=device.type == "cuda")
        p, y = predict_probs(model, loader, device, amp)
        pred = (p >= 0.5).astype(int)
        rows.append({
            "modele": model_name, "perturbation": kind, "niveau": level, "severite": severity, "n": len(y),
            "accuracy": accuracy_score(y, pred), "f1_fake": f1_score(y, pred, zero_division=0),
            "recall_fake": recall_score(y, pred, pos_label=1, zero_division=0),
            "recall_real": recall_score(y, pred, pos_label=0, zero_division=0),
            "roc_auc": roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"),
            "prob_fake_moyenne": float(p.mean()),
        })
        if verbose:
            r = rows[-1]
            print(f"{model_name:4s} | {kind:9s} {level!s:>5s} | acc {r['accuracy']:.4f} | AUC {r['roc_auc']:.4f} "
                  f"| rappel REAL {r['recall_real']:.3f} FAKE {r['recall_fake']:.3f}", flush=True)
    return pd.DataFrame(rows)


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Precision propre, moyenne sous perturbation, et pire cas, par modele."""
    out = []
    for name, d in df.groupby("modele", sort=False):
        clean = d.loc[d.perturbation == "propre", "accuracy"].iloc[0]
        pert = d[d.perturbation != "propre"]
        row = {"modele": name, "acc_propre": clean, "acc_moyenne_perturbee": pert.accuracy.mean()}
        for kind in PERTURBATIONS:
            row[f"acc_moy_{kind}"] = pert.loc[pert.perturbation == kind, "accuracy"].mean()
        worst = pert.loc[pert.accuracy.idxmin()]
        row["pire_cas"] = f"{worst.perturbation} {worst.niveau}"
        row["acc_pire_cas"] = worst.accuracy
        out.append(row)
    return pd.DataFrame(out).set_index("modele")


def plot_robustness(df: pd.DataFrame, out_path=None, metric="accuracy"):
    """Une courbe par modele, un graphique par perturbation : metrique selon le niveau."""
    import matplotlib.pyplot as plt
    kinds = list(PERTURBATIONS)
    fig, axes = plt.subplots(1, len(kinds), figsize=(4.2 * len(kinds), 3.8), sharey=True)
    styles = {"cnn": ("#1f77b4", "s"), "vit": ("#d62728", "o")}
    for ax, kind in zip(axes, kinds):
        for name, d in df.groupby("modele", sort=False):
            clean = d[d.perturbation == "propre"]
            dk = pd.concat([clean, d[d.perturbation == kind]]).sort_values("severite")
            color, marker = styles.get(name.lower(), (None, "o"))
            ax.plot(dk.severite, dk[metric], marker=marker, color=color, label=name.upper())
        ax.set_xticks(range(len(PERTURBATIONS[kind]) + 1))
        ax.set_xticklabels(["propre"] + [str(l) for l in PERTURBATIONS[kind]], fontsize=8)
        ax.set_title(kind)
        ax.set_xlabel(LEVEL_NAMES[kind])
        ax.axhline(0.5, color="grey", lw=0.8, ls="--")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(metric)
    axes[0].set_ylim(min(0.4, float(df[metric].min()) - 0.02), 1.01)
    axes[-1].legend(loc="best")
    fig.suptitle("Robustesse sur le test CIFAKE (ligne pointillee = hasard)")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


def plot_examples(test_csv, raw_dir, out_path=None, n=3, seed=42):
    """Montre a quoi ressemblent les perturbations (le niveau le plus fort de chaque type)."""
    import matplotlib.pyplot as plt
    frame = pd.read_csv(test_csv)
    sample = pd.concat([frame[frame.label == 0].sample(n, random_state=seed),
                        frame[frame.label == 1].sample(n, random_state=seed)])
    conds = [("propre", 0)] + [(k, v[len(v) // 2]) for k, v in PERTURBATIONS.items()] \
        + [(k, v[-1]) for k, v in PERTURBATIONS.items()]
    fig, axes = plt.subplots(len(sample), len(conds), figsize=(1.6 * len(conds), 1.7 * len(sample)))
    for r, (idx, row) in enumerate(sample.iterrows()):
        img = Image.open(Path(raw_dir) / row.filepath)
        for c, (kind, lvl) in enumerate(conds):
            x = perturb(img, kind, lvl, seed=seed * 1_000_003 + idx)
            axes[r, c].imshow(x.permute(1, 2, 0).numpy(), interpolation="nearest")
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(kind if kind == "propre" else f"{kind}\n{lvl}", fontsize=8)
            if c == 0:
                axes[r, c].set_ylabel("REAL" if row.label == 0 else "FAKE", fontsize=8)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig
