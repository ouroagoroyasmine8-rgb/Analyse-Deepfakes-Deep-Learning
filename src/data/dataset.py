from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


class CifakeDataset(Dataset):
    def __init__(self, csv_path: Path, raw_dir: Path, transform=None) -> None:
        frame = pd.read_csv(csv_path)
        self.raw_dir = Path(raw_dir)
        self.transform = transform
        self.filepaths = frame["filepath"].tolist()
        self.labels = frame["label"].tolist()

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = Image.open(self.raw_dir / self.filepaths[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = torch.tensor(self.labels[index], dtype=torch.long)
        return image, label
