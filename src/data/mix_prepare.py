"""Jeu d'images combiné : Tiny-GenImage + Defactify + Unsplash.

Pourquoi : entraîné sur Tiny-GenImage seul, le modèle prend beaucoup de belles photos réelles
pour des images IA (ses photos réelles sont toutes des clichés amateurs d'ImageNet). On ajoute :
- Defactify : photos COCO + images de générateurs récents (SD 2.1, SDXL, SD 3, DALL·E 3, Midjourney v6),
  générées à partir des mêmes légendes que les photos réelles ;
- Unsplash : ~15 000 photos réelles professionnelles.

Toutes les images reçoivent le même traitement (uniformise : 256 px, recadrage central, JPEG 95).
Les chemins des manifests sont relatifs à data/raw.

Partitions (aucune image de test n'est vue à l'entraînement) :
- train : GenImage train + Defactify train (90 %) + Unsplash (80 %)
- val   : GenImage val   + Defactify train (10 %) + Unsplash (10 %)
- test  : GenImage test  + Defactify validation   + Unsplash (10 %)

    python src/data/mix_prepare.py   (après genimage_prepare.py)
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import pyarrow.parquet as pq
import yaml

from src.data.genimage_dataset import uniformise
from src.data.genimage_prepare import save_with_retry

RAW = ROOT / "data" / "raw"
DEFACTIFY_GEN = {0: "Real-COCO", 1: "SD21", 2: "SDXL", 3: "SD3", 4: "DALLE3", 5: "MJ6"}


def _image_bytes(cell) -> bytes:
    return cell["bytes"] if isinstance(cell, dict) else cell


def convert_defactify(job: tuple[str, str, int, int]) -> list[dict]:
    parquet_path, split, size, quality = job
    table = pq.read_table(parquet_path, columns=["Image", "Label_A", "Label_B"])
    stem = Path(parquet_path).stem
    rows = []
    for i, (img, la, lb) in enumerate(zip(table.column("Image").to_pylist(), table.column("Label_A").to_pylist(),
                                          table.column("Label_B").to_pylist())):
        gen = DEFACTIFY_GEN.get(int(lb), f"gen{lb}")
        rel = Path("defactify") / "images" / split / gen / f"{stem}_{i:05d}.jpg"
        dest = RAW / rel
        if not dest.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                save_with_retry(uniformise(_image_bytes(img), size), dest, quality)
            except Exception as exc:  # image illisible : on l'ignore
                print(f"ignorée {rel} : {exc}", flush=True)
                continue
        rows.append({"filepath": rel.as_posix(), "label": int(la), "generator": gen, "source": "defactify",
                     "split_src": split})
    return rows


def convert_unsplash(job: tuple[str, int, int]) -> list[dict]:
    parquet_path, size, quality = job
    table = pq.read_table(parquet_path, columns=["image"])
    stem = Path(parquet_path).stem.split("-")[1]
    rows = []
    for i, img in enumerate(table.column("image").to_pylist()):
        rel = Path("unsplash") / "images" / f"{stem}_{i:05d}.jpg"
        dest = RAW / rel
        if not dest.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                save_with_retry(uniformise(_image_bytes(img), size), dest, quality)
            except Exception as exc:
                print(f"ignorée {rel} : {exc}", flush=True)
                continue
        rows.append({"filepath": rel.as_posix(), "label": 0, "generator": "Real-Unsplash", "source": "unsplash"})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Préparation du jeu combiné")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "mix.yaml")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    size, quality = int(cfg["data"]["stored_size"]), int(cfg["data"]["jpeg_quality"])
    seed = int(cfg["project"]["seed"])
    out = ROOT / cfg["data"]["processed_dir"]
    out.mkdir(parents=True, exist_ok=True)

    d_jobs = [(str(f), "train" if f.name.startswith("train") else "validation", size, quality)
              for f in sorted((RAW / "defactify" / "data").glob("*.parquet"))]
    u_jobs = [(str(f), size, quality) for f in sorted((RAW / "unsplash" / "data").glob("*.parquet"))]
    defactify, unsplash = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job, rows in zip(d_jobs, pool.map(convert_defactify, d_jobs)):
            defactify.extend(rows)
            print(f"{Path(job[0]).name} : {len(rows)} images", flush=True)
        for job, rows in zip(u_jobs, pool.map(convert_unsplash, u_jobs)):
            unsplash.extend(rows)
            print(f"{Path(job[0]).name} : {len(rows)} images", flush=True)

    d = pd.DataFrame(defactify)
    u = pd.DataFrame(unsplash).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(u)
    u_split = {"train": u.iloc[: int(0.8 * n)], "val": u.iloc[int(0.8 * n): int(0.9 * n)], "test": u.iloc[int(0.9 * n):]}

    d_train_all = d[d.split_src == "train"].drop(columns="split_src")
    d_val = d_train_all.groupby("generator", group_keys=False).sample(frac=0.1, random_state=seed)
    d_train = d_train_all.drop(d_val.index)
    d_test = d[d.split_src == "validation"].drop(columns="split_src")

    # Tiny-GenImage : chemins rendus relatifs à data/raw, réel renommé « Real-ImageNet »
    def genimage(split: str) -> pd.DataFrame:
        g = pd.read_csv(ROOT / "data" / "processed" / "genimage" / f"{split}.csv")
        g["filepath"] = "genimage/" + g["filepath"]
        g["generator"] = g["generator"].replace({"Real": "Real-ImageNet"})
        g["source"] = "genimage"
        return g

    parts = {"train": [genimage("train"), d_train, u_split["train"]],
             "val": [genimage("val"), d_val, u_split["val"]],
             "test": [genimage("test"), d_test, u_split["test"]]}
    for name, frames in parts.items():
        frame = pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        frame.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(frame)} images | REAL {int((frame.label == 0).sum())} FAKE {int((frame.label == 1).sum())}")
        print("   ", frame.groupby("generator").size().to_dict())


if __name__ == "__main__":
    main()
