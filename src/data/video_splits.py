"""Génère les manifests CSV vidéo de FaceForensics++ à partir des partitions officielles.

Les fichiers officiels train.json / val.json / test.json listent des paires
d'identifiants [cible, source]. Pour chaque paire (a, b) :
- vidéos originales : a.mp4 et b.mp4 (label 0, REAL) ;
- vidéos manipulées : a_b.mp4 et b_a.mp4 pour chaque méthode (label 1, FAKE).
Les partitions ne partagent aucun identifiant : aucune personne n'apparaît dans deux partitions.

Sortie : data/processed/video/videos_{train,val,test}.csv
(colonnes filepath,label,method,video_id ; filepath relatif à raw_dir).

Usage (depuis la racine du projet) :
    python src/data/video_splits.py                     # vérifie que toutes les vidéos existent
    python src/data/video_splits.py --skip-file-check   # avant le téléchargement complet
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_split_pairs(splits_dir: Path, splits_url: str, split: str) -> list[list[str]]:
    """Lit <split>.json ; le télécharge depuis le dépôt officiel FF++ s'il manque."""
    path = splits_dir / f"{split}.json"
    if not path.is_file():
        splits_dir.mkdir(parents=True, exist_ok=True)
        url = f"{splits_url}/{split}.json"
        print(f"Téléchargement de {url}")
        with urllib.request.urlopen(url, timeout=60) as r:
            path.write_bytes(r.read())
    pairs = json.loads(path.read_text(encoding="utf-8"))
    if not all(isinstance(p, list) and len(p) == 2 for p in pairs):
        raise ValueError(f"{path} : liste de paires [cible, source] attendue")
    return pairs


def build_rows(pairs: list[list[str]], methods: list[str], compression: str) -> list[dict]:
    rows = []
    for a, b in pairs:
        for vid in (a, b):
            rows.append({"filepath": f"original_sequences/youtube/{compression}/videos/{vid}.mp4",
                         "label": 0, "method": "original", "video_id": vid})
        for method in methods:
            for vid in (f"{a}_{b}", f"{b}_{a}"):
                rows.append({"filepath": f"manipulated_sequences/{method}/{compression}/videos/{vid}.mp4",
                             "label": 1, "method": method, "video_id": vid})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Manifests CSV FaceForensics++")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "video.yaml")
    parser.add_argument("--skip-file-check", action="store_true",
                        help="ne pas vérifier la présence des .mp4")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = cfg["data"]
    raw_dir = ROOT / data["raw_dir"]
    out_dir = ROOT / data["processed_dir"]
    splits_dir = ROOT / data["splits_dir"]
    seed = int(cfg["project"]["seed"])
    out_dir.mkdir(parents=True, exist_ok=True)

    frames, ids_by_split = {}, {}
    for split in data["splits"]:
        pairs = load_split_pairs(splits_dir, data["splits_url"], split)
        ids_by_split[split] = {i for p in pairs for i in p}
        df = pd.DataFrame(build_rows(pairs, list(data["methods"]), data["compression"]))
        # Mélange reproductible (comme les autres manifests du projet)
        frames[split] = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Contrôle 1 : aucune identité partagée entre partitions
    names = list(ids_by_split)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = ids_by_split[a] & ids_by_split[b]
            if common:
                raise RuntimeError(f"Fuite entre {a} et {b} : identifiants communs {sorted(common)[:5]}")

    # Contrôle 2 : toutes les vidéos existent
    if not args.skip_file_check:
        for split, df in frames.items():
            missing = [p for p in df["filepath"] if not (raw_dir / p).is_file()]
            if missing:
                raise FileNotFoundError(
                    f"{split} : {len(missing)} vidéos manquantes, ex. {missing[:3]} "
                    "(utiliser --skip-file-check si le téléchargement est partiel)")

    for split, df in frames.items():
        # LF forcé : fichiers identiques sous Windows et Linux/Colab
        df.to_csv(out_dir / f"videos_{split}.csv", index=False, lineterminator="\n")
        n_real, n_fake = int((df["label"] == 0).sum()), int((df["label"] == 1).sum())
        print(f"{split:5s}: {len(df):5d} vidéos | REAL={n_real:4d} FAKE={n_fake:5d} "
              f"| identités={len(ids_by_split[split])}")
    print(f"Manifests écrits dans {out_dir}")


if __name__ == "__main__":
    main()
