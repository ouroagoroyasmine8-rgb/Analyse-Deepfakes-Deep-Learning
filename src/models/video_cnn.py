"""Classifieur de visages pour FaceForensics++ : EfficientNet-B0 pré-entraîné (ImageNet).

Entrée : visages RGB 224x224 normalisés avec les statistiques ImageNet.
Sortie : logits (B, 2), comme les modèles image et audio du projet.
"""
from __future__ import annotations

from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def build_video_model(cfg: dict, pretrained: bool | None = None) -> nn.Module:
    """Construit le modèle depuis configs/video.yaml.

    pretrained=None : valeur de la config. Mettre False quand on recharge un
    checkpoint (inutile de retélécharger les poids ImageNet).
    """
    model_cfg = cfg["model"]
    use_pretrained = bool(model_cfg["pretrained"]) if pretrained is None else pretrained
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if use_pretrained else None)
    in_features = model.classifier[1].in_features  # 1280
    # Nouvelle tête à 2 classes (REAL, FAKE)
    model.classifier = nn.Sequential(
        nn.Dropout(float(model_cfg["dropout"])),
        nn.Linear(in_features, int(model_cfg["num_classes"])),
    )
    return model
