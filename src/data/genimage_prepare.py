"""Préparation de Tiny-GenImage : parquet Hugging Face -> JPEG uniformes + manifests CSV.

Piège connu de GenImage : les images réelles sont des JPEG, les images générées des PNG.
Un modèle peut alors apprendre « JPEG = réel » au lieu de détecter la génération.
On traite donc TOUTES les images de la même façon :
    RGB -> côté court à 256 px (bicubique) -> recadrage central 256x256 -> JPEG qualité 95.

Sorties :
    data/raw/genimage/images/<split>/<generateur>/<index>.jpg
    data/processed/genimage/{train,val,test}.csv   colonnes : filepath,label,generator

- train/val : split « train » HF (28 000 images), 10 % pour la validation, stratifié par générateur ;
- test      : split « validation » HF (7 000 images), utilisé une seule fois à la fin.

    python src/data/genimage_prepare.py
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import pyarrow.parquet as pq
import yaml
from PIL import Image

from src.data.genimage_dataset import uniformise

GENERATORS = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]


def save_with_retry(image: Image.Image, dest: Path, quality: int, attempts: int = 5) -> None:
    """Sur un SSD externe en exFAT, une écriture peut échouer ponctuellement (Errno 22) : on réessaie."""
    for attempt in range(attempts):
        try:
            image.save(dest, "JPEG", quality=quality)
            return
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.5 * (attempt + 1))


def convert_file(job: tuple[str, str, str, int, int]) -> list[dict]:
    parquet_path, split, out_root, size, quality = job
    table = pq.read_table(parquet_path, columns=["image", "label", "generator"])
    stem = Path(parquet_path).stem
    rows = []
    for i, (img, label, gen) in enumerate(zip(table.column("image").to_pylist(),
                                               table.column("label").to_pylist(),
                                               table.column("generator").to_pylist())):
        name = GENERATORS[int(gen)]
        rel = Path("images") / split / name / f"{stem}_{i:05d}.jpg"
        dest = Path(out_root) / rel
        if not dest.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            save_with_retry(uniformise(img["bytes"], size), dest, quality)
        rows.append({"filepath": rel.as_posix(), "label": int(label), "generator": name})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Préparation de Tiny-GenImage")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "genimage.yaml")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data = cfg["data"]
    parquet_dir = ROOT / data["parquet_dir"]
    out_root = ROOT / data["raw_dir"]
    processed = ROOT / data["processed_dir"]
    processed.mkdir(parents=True, exist_ok=True)

    jobs = []
    for split_hf, split in (("train", "train"), ("validation", "test")):
        for f in sorted(parquet_dir.glob(f"{split_hf}-*.parquet")):
            jobs.append((str(f), split, str(out_root), int(data["stored_size"]), int(data["jpeg_quality"])))
    if not jobs:
        raise FileNotFoundError(f"Aucun parquet dans {parquet_dir}")

    rows: dict[str, list[dict]] = {"train": [], "test": []}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job, result in zip(jobs, pool.map(convert_file, jobs)):
            rows[job[1]].extend(result)
            print(f"{Path(job[0]).name} : {len(result)} images", flush=True)

    train_full = pd.DataFrame(rows["train"])
    test = pd.DataFrame(rows["test"])
    # Validation stratifiée par générateur (le réel compte comme un « générateur »)
    val = train_full.groupby("generator", group_keys=False).sample(frac=float(data["val_ratio"]),
                                                                     random_state=int(cfg["project"]["seed"]))
    train = train_full.drop(val.index)
    for name, frame in (("train", train), ("val", val), ("test", test)):
        frame = frame.sample(frac=1.0, random_state=0).reset_index(drop=True)
        frame.to_csv(processed / f"{name}.csv", index=False)
        counts = frame.groupby("generator").size().to_dict()
        print(f"{name}: {len(frame)} images | REAL {int((frame.label == 0).sum())} "
              f"FAKE {int((frame.label == 1).sum())} | {counts}")


if __name__ == "__main__":
    main()
