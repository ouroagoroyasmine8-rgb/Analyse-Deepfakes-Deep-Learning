"""Dataset et transformations pour Tiny-GenImage (images 256x256 préparées par genimage_prepare.py)."""
from __future__ import annotations

import io
import random
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms as T


def uniformise(image: Image.Image | bytes, size: int = 256) -> Image.Image:
    """Même traitement pour toutes les images, réelles ou générées (et celles déposées dans la démo) :
    côté court à `size` px puis recadrage central carré."""
    if isinstance(image, (bytes, bytearray)):
        image = Image.open(io.BytesIO(image))
    image = image.convert("RGB")
    w, h = image.size
    scale = size / min(w, h)
    image = image.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BICUBIC)
    w, h = image.size
    left, top = (w - size) // 2, (h - size) // 2
    return image.crop((left, top, left + size, top + size))


class RandomJPEG:
    """Recompression JPEG aléatoire : imite les photos partagées sur internet."""

    def __init__(self, p: float, quality: tuple[int, int]) -> None:
        self.p, self.quality = p, quality

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return image
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=random.randint(*self.quality))
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


class RandomBlur:
    def __init__(self, p: float) -> None:
        self.p = p

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return image
        return image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))


def build_genimage_transforms(train: bool, cfg: dict, mean, std) -> T.Compose:
    size = int(cfg["data"]["image_size"])
    if not train:
        # Évaluation : recadrage central, aucune dégradation
        return T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size),
                          T.ToTensor(), T.Normalize(mean, std)])
    aug = cfg["augment"]
    return T.Compose([
        RandomJPEG(float(aug["jpeg_prob"]), tuple(aug["jpeg_quality"])),
        RandomBlur(float(aug["blur_prob"])),
        T.RandomResizedCrop(size, scale=tuple(aug["crop_scale"]), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


class GenImageDataset(Dataset):
    def __init__(self, csv_path: Path, raw_dir: Path, transform=None) -> None:
        frame = pd.read_csv(csv_path)
        self.raw_dir = Path(raw_dir)
        self.transform = transform
        self.filepaths = frame["filepath"].tolist()
        self.labels = frame["label"].astype(int).tolist()
        self.generators = frame["generator"].tolist()

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = Image.open(self.raw_dir / self.filepaths[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(self.labels[index], dtype=torch.long)
