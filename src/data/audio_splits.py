"""Génère les manifests CSV audio à partir des protocoles officiels ASVspoof 2019 LA.

Les partitions officielles train / dev / eval sont conservées telles quelles
(aucun redécoupage). Sortie : data/processed/audio/{train,dev,eval}.csv avec
les colonnes filepath,label,speaker,attack_id (filepath relatif à raw_dir).

Usage (depuis la racine du projet) :
    python src/data/audio_splits.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]

# Même convention que la partie image : 0 = REAL (bonafide), 1 = FAKE (spoof)
KEY_TO_LABEL = {"bonafide": 0, "spoof": 1}

# Fichier de protocole et dossier audio pour chaque partition officielle
PROTOCOLS = {
    "train": ("ASVspoof2019.LA.cm.train.trn.txt", "ASVspoof2019_LA_train"),
    "dev": ("ASVspoof2019.LA.cm.dev.trl.txt", "ASVspoof2019_LA_dev"),
    "eval": ("ASVspoof2019.LA.cm.eval.trl.txt", "ASVspoof2019_LA_eval"),
}
PROTOCOL_DIR = "ASVspoof2019_LA_cm_protocols"


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_protocol(la_dir: Path, raw_dir: Path, split: str) -> pd.DataFrame:
    """Lit un fichier de protocole : SPEAKER FILE_ID - ATTACK_ID KEY."""
    protocol_name, audio_dir = PROTOCOLS[split]
    protocol_path = la_dir / PROTOCOL_DIR / protocol_name
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Protocole introuvable : {protocol_path}")

    rows = []
    with protocol_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"{protocol_path}:{line_no} : 5 colonnes attendues, lu {parts}")
            speaker, file_id, _, attack_id, key = parts
            if key not in KEY_TO_LABEL:
                raise ValueError(f"{protocol_path}:{line_no} : clé inconnue {key!r}")
            audio_path = la_dir / audio_dir / "flac" / f"{file_id}.flac"
            rows.append(
                {
                    "filepath": audio_path.relative_to(raw_dir).as_posix(),
                    "label": KEY_TO_LABEL[key],
                    "speaker": speaker,
                    # '-' dans le protocole = pas d'attaque (bonafide)
                    "attack_id": "bonafide" if attack_id == "-" else attack_id,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Manifests CSV ASVspoof 2019 LA")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "audio.yaml")
    parser.add_argument(
        "--skip-file-check",
        action="store_true",
        help="ne pas vérifier la présence des .flac (utile si seuls les protocoles sont présents)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    # Chemins relatifs à la racine du projet (comme train_audio.py / evaluate_audio.py)
    raw_dir = ROOT / cfg["data"]["raw_dir"]
    la_dir = raw_dir / cfg["data"]["la_dir"]
    out_dir = ROOT / cfg["data"]["processed_dir"]
    seed = int(cfg["project"]["seed"])
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = {}
    for split in cfg["data"]["splits"]:
        df = read_protocol(la_dir, raw_dir, split)
        # Mélange reproductible (comme les splits image) : un sous-ensemble
        # pris en tête de fichier contient alors les deux classes.
        frames[split] = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Contrôle 1 : aucun fichier partagé entre partitions
    names = list(frames)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            common = set(frames[a]["filepath"]) & set(frames[b]["filepath"])
            if common:
                raise RuntimeError(f"Fuite entre {a} et {b} : {len(common)} fichiers communs")

    # Contrôle 2 : tous les fichiers audio existent
    if not args.skip_file_check:
        for split, df in frames.items():
            missing = [p for p in df["filepath"] if not (raw_dir / p).is_file()]
            if missing:
                raise FileNotFoundError(f"{split} : {len(missing)} fichiers manquants, ex. {missing[:3]}")

    for split, df in frames.items():
        # Fin de ligne LF forcée : fichiers identiques octet pour octet sous Windows et Linux/Colab
        df.to_csv(out_dir / f"{split}.csv", index=False, lineterminator="\n")
        counts = df["label"].value_counts().sort_index().to_dict()
        n_real, n_fake = counts.get(0, 0), counts.get(1, 0)
        attacks = sorted(a for a in df["attack_id"].unique() if a != "bonafide")
        print(
            f"{split:5s}: {len(df):6d} fichiers | REAL={n_real:6d} FAKE={n_fake:6d} "
            f"| ratio FAKE/REAL={n_fake / max(n_real, 1):.1f} | attaques={','.join(attacks)}"
        )
    print(f"Manifests écrits dans {out_dir}")


if __name__ == "__main__":
    main()
