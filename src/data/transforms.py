from __future__ import annotations

from torchvision import transforms as T

DEFAULT_MEAN = (0.5, 0.5, 0.5)
DEFAULT_STD = (0.5, 0.5, 0.5)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(
    train: bool,
    mean: tuple[float, float, float] = DEFAULT_MEAN,
    std: tuple[float, float, float] = DEFAULT_STD,
    resize: int | None = None,
) -> T.Compose:
    ops: list = []
    if resize is not None:
        ops.append(T.Resize((resize, resize)))
    if train:
        ops.append(T.RandomHorizontalFlip(p=0.5))
    ops.append(T.ToTensor())
    ops.append(T.Normalize(mean=mean, std=std))
    return T.Compose(ops)
