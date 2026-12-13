"""Petit CNN pour la détection de voix synthétique (baseline ASVspoof 2019 LA).

Entrée : formes d'onde (B, N) à 16 kHz.
1. Front-end log-mel (torchaudio) -> (B, 1, n_mels, T).
2. 4 blocs Conv-BN-ReLU-MaxPool.
3. Pooling adaptatif global : le modèle accepte n'importe quelle durée.
4. Dropout + couche linéaire -> logits (B, 2), comme le SimpleCNN image.
"""
from __future__ import annotations

import torch
import torchaudio
from torch import nn


class LogMel(nn.Module):
    """Spectrogramme log-mel calculé dans le modèle (donc sur GPU si dispo)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        f_min: float = 20.0,
        f_max: float = 8000.0,
    ) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            power=2.0,
        )

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        # Calcul en float32 même si le reste du modèle passe en précision mixte
        with torch.autocast(device_type=wave.device.type, enabled=False):
            spec = self.mel(wave.float())
        return torch.log(spec + 1e-6).unsqueeze(1)  # (B, 1, n_mels, T)


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class AudioCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        channels: tuple[int, ...] = (16, 32, 64, 128),
        dropout: float = 0.3,
        **feature_kwargs,
    ) -> None:
        super().__init__()
        self.frontend = LogMel(**feature_kwargs)
        # Normalisation apprise de l'entrée (le log-mel n'est pas centré)
        self.input_norm = nn.BatchNorm2d(1)
        blocks = []
        c_in = 1
        for c_out in channels:
            blocks.append(conv_block(c_in, c_out))
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c_in, num_classes),
        )

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(self.frontend(wave))
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_audio_model(cfg: dict) -> AudioCNN:
    """Construit le modèle à partir de configs/audio.yaml."""
    feats = cfg["features"]
    return AudioCNN(
        num_classes=int(cfg["model"]["num_classes"]),
        channels=tuple(int(c) for c in cfg["model"]["channels"]),
        dropout=float(cfg["model"]["dropout"]),
        sample_rate=int(cfg["data"]["sample_rate"]),
        n_fft=int(feats["n_fft"]),
        win_length=int(feats["win_length"]),
        hop_length=int(feats["hop_length"]),
        n_mels=int(feats["n_mels"]),
        f_min=float(feats["f_min"]),
        f_max=float(feats["f_max"]),
    )
