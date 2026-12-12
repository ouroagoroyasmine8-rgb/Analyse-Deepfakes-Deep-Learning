"""Dataset PyTorch des visages extraits (FaceForensics++) et agrégation par vidéo.

Le modèle classe chaque visage indépendamment ; le score d'une vidéo est la
moyenne des prob_fake de ses visages (`aggregate_by_video`). Toutes les
métriques officielles sont calculées au niveau vidéo.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


def read_frames_csv(csv_path: Path) -> pd.DataFrame:
    # dtype str : les identifiants FF++ ("000", "071_054") ne doivent pas devenir des entiers
    return pd.read_csv(csv_path, dtype={"video_id": str})


class FrameDataset(Dataset):
    def __init__(self, csv_path: Path, interim_dir: Path, transform=None) -> None:
        frame = read_frames_csv(csv_path)
        self.interim_dir = Path(interim_dir)
        self.transform = transform
        self.filepaths = frame["filepath"].tolist()
        self.labels = frame["label"].astype(int).tolist()
        self.videos = frame["video"].tolist()
        self.methods = frame["method"].tolist()

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = Image.open(self.interim_dir / self.filepaths[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(self.labels[index], dtype=torch.long)


def video_subset_indices(dataset: FrameDataset, videos_per_class: int, seed: int) -> list[int]:
    """Indices de toutes les images de quelques vidéos par classe (mode --smoke).

    La sélection se fait par vidéo, jamais par image, pour garder des vidéos complètes.
    """
    rng = np.random.default_rng(seed)
    video_label = dict(zip(dataset.videos, dataset.labels))
    chosen: set[str] = set()
    for cls in (0, 1):
        candidates = sorted(v for v, lab in video_label.items() if lab == cls)
        take = min(videos_per_class, len(candidates))
        chosen.update(rng.choice(candidates, size=take, replace=False).tolist() if take else [])
    return [i for i, v in enumerate(dataset.videos) if v in chosen]


def aggregate_by_video(videos: list[str], labels: np.ndarray, methods: list[str],
                       prob_fake: np.ndarray) -> pd.DataFrame:
    """Score vidéo = moyenne des prob_fake de ses images."""
    frame = pd.DataFrame({"filepath": videos, "label": labels, "method": methods, "prob_fake": prob_fake})
    grouped = frame.groupby("filepath", sort=True)
    out = grouped.agg(label=("label", "first"), method=("method", "first"),
                      prob_fake=("prob_fake", "mean"), n_frames=("prob_fake", "size")).reset_index()
    if (grouped["label"].nunique() > 1).any():
        raise ValueError("Une vidéo a des images avec des labels différents : manifest incohérent")
    return out
