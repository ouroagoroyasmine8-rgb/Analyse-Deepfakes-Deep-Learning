"""Dataset PyTorch pour ASVspoof 2019 LA : renvoie (forme d'onde, label).

Les fichiers .flac sont lus avec soundfile (indépendant du backend de
torchaudio). Chaque extrait est ramené à une durée fixe :
- trop court : répété jusqu'à la longueur voulue ;
- trop long : fenêtre aléatoire en entraînement, début du fichier sinon
  (dev / eval restent ainsi déterministes et reproductibles).
Le log-mel est calculé dans le modèle (src/models/audio_cnn.py), donc sur GPU
lorsqu'il est disponible.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset


def fix_length(wave: np.ndarray, num_samples: int, random_crop: bool) -> np.ndarray:
    """Ramène `wave` (1D) à exactement `num_samples` échantillons."""
    length = wave.shape[0]
    if length == 0:
        return np.zeros(num_samples, dtype=np.float32)
    if length < num_samples:
        repeats = int(np.ceil(num_samples / length))
        return np.tile(wave, repeats)[:num_samples]
    if length > num_samples and random_crop:
        # torch.randint : graine gérée par PyTorch dans chaque worker du DataLoader
        start = int(torch.randint(0, length - num_samples + 1, (1,)).item())
        return wave[start : start + num_samples]
    return wave[:num_samples]


class AudioDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        raw_dir: Path,
        sample_rate: int = 16000,
        clip_seconds: float = 4.0,
        train: bool = False,
    ) -> None:
        frame = pd.read_csv(csv_path)
        self.raw_dir = Path(raw_dir)
        self.sample_rate = sample_rate
        self.num_samples = int(round(sample_rate * clip_seconds))
        self.train = train
        self.filepaths = frame["filepath"].tolist()
        self.labels = frame["label"].astype(int).tolist()
        # Colonne optionnelle (présente dans les manifests ASVspoof)
        self.attack_ids = frame["attack_id"].tolist() if "attack_id" in frame else None

    def __len__(self) -> int:
        return len(self.filepaths)

    def load_wave(self, index: int) -> np.ndarray:
        path = self.raw_dir / self.filepaths[index]
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        if sr != self.sample_rate:
            # ASVspoof 2019 est déjà en 16 kHz : un autre taux signale un problème de données
            raise ValueError(f"{path} : {sr} Hz au lieu de {self.sample_rate} Hz")
        return data.mean(axis=1)  # mono

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        wave = fix_length(self.load_wave(index), self.num_samples, random_crop=self.train)
        label = torch.tensor(self.labels[index], dtype=torch.long)
        return torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32)), label


def balanced_indices(labels: list[int], per_class: int, seed: int) -> list[int]:
    """Indices d'un petit sous-ensemble équilibré (mode --smoke)."""
    rng = np.random.default_rng(seed)
    labels_arr = np.asarray(labels)
    chosen: list[int] = []
    for cls in (0, 1):
        idx = np.flatnonzero(labels_arr == cls)
        take = min(per_class, idx.size)
        chosen.extend(rng.choice(idx, size=take, replace=False).tolist())
    rng.shuffle(chosen)
    return [int(i) for i in chosen]
