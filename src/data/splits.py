from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

CLASS_TO_IDX = {"REAL": 0, "FAKE": 1}


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect(raw_dir: Path, split: str) -> pd.DataFrame:
    rows = []
    for cls, idx in CLASS_TO_IDX.items():
        cls_dir = raw_dir / split / cls
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Dossier introuvable: {cls_dir}")
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rows.append({"filepath": p.relative_to(raw_dir).as_posix(), "label": idx})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = Path(cfg["data"]["raw_dir"])
    out_dir = Path(cfg["data"]["processed_dir"])
    val_ratio = float(cfg["data"]["val_ratio"])
    seed = int(cfg["project"]["seed"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = collect(raw_dir, "train")
    test_df = collect(raw_dir, "test")

    train_split, val_split = train_test_split(
        train_df,
        test_size=val_ratio,
        stratify=train_df["label"],
        random_state=seed,
        shuffle=True,
    )

    train_split = train_split.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_split = val_split.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    test_df = test_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    train_split.to_csv(out_dir / "train.csv", index=False)
    val_split.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    for name, df in (("train", train_split), ("val", val_split), ("test", test_df)):
        counts = df["label"].value_counts().sort_index().to_dict()
        print(f"{name:5s}: {len(df):6d} images | REAL={counts.get(0, 0):6d} FAKE={counts.get(1, 0):6d}")


if __name__ == "__main__":
    main()
