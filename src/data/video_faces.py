"""Extraction des visages des vidéos FaceForensics++ (à lancer une seule fois).

Pour chaque vidéo des manifests data/processed/video/videos_<split>.csv :
1. `frames_per_video` images réparties uniformément sur toute la vidéo ;
2. détection du visage avec YuNet (OpenCV, léger, fonctionne sur CPU) ;
3. recadrage carré autour du visage le plus confiant (+ marge), redimensionné en 224x224 ;
4. sauvegarde JPEG dans data/interim/video/faces/<méthode>/<video_id>/<image>.jpg.

Sortie : data/interim/video/frames_<split>.csv (une ligne par visage) avec les colonnes
filepath (relatif à interim_dir), label, method, video_id, video (chemin de la vidéo,
identique au filepath du manifest vidéo), frame_idx, face_found.

Reprise possible : une vidéo déjà traitée (fichier _done.json) n'est pas recalculée.

Usage :
    python src/data/video_faces.py                    # toutes les partitions
    python src/data/video_faces.py --only-existing    # ignore les vidéos absentes (téléchargement partiel)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
import yaml

DETECT_MAX_SIDE = 640  # la détection se fait sur une image réduite (plus rapide), la découpe sur l'originale

_detector = None  # un détecteur par processus
_settings: dict = {}


def ensure_detector(model_path: Path, url: str) -> None:
    if model_path.is_file():
        return
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Téléchargement du détecteur YuNet : {url}")
    with urllib.request.urlopen(url, timeout=120) as r:
        model_path.write_bytes(r.read())


def init_worker(settings: dict) -> None:
    global _detector, _settings
    cv2.setNumThreads(1)  # évite la sur-souscription CPU entre processus
    try:  # masque les avertissements bénins d'OpenCV (backend du détecteur)
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except AttributeError:
        pass
    _settings = settings
    _detector = cv2.FaceDetectorYN.create(settings["detector_model"], "", (320, 320),
                                          float(settings["score_threshold"]))


def frame_indices(n_frames: int, k: int) -> list[int]:
    """k indices répartis uniformément sur [0, n_frames - 1]."""
    if n_frames <= 0:
        return []
    return sorted(set(np.linspace(0, n_frames - 1, num=min(k, n_frames)).round().astype(int).tolist()))


def detect_face(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Boîte (x, y, w, h) du visage le plus confiant, en coordonnées de l'image originale."""
    h, w = frame.shape[:2]
    scale = min(1.0, DETECT_MAX_SIDE / max(h, w))
    small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame
    _detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = _detector.detect(small)
    if faces is None or len(faces) == 0:
        return None
    best = faces[int(np.argmax(faces[:, -1]))]  # dernière colonne = score
    x, y, bw, bh = (best[:4] / scale).tolist()
    return int(x), int(y), int(bw), int(bh)


def square_crop(frame: np.ndarray, box: tuple[int, int, int, int] | None, margin: float) -> np.ndarray:
    """Recadrage carré autour de la boîte (avec marge), ou central si box est None."""
    h, w = frame.shape[:2]
    if box is None:
        side = min(h, w)
        cx, cy = w / 2, h / 2
    else:
        x, y, bw, bh = box
        side = max(bw, bh) * (1.0 + margin)
        cx, cy = x + bw / 2, y + bh / 2
    side = int(min(side, h, w))
    # On décale le carré pour qu'il reste dans l'image (pas de bord noir)
    x0 = int(np.clip(cx - side / 2, 0, w - side))
    y0 = int(np.clip(cy - side / 2, 0, h - side))
    return frame[y0:y0 + side, x0:x0 + side]


def process_video(row: dict) -> tuple[list[dict], str]:
    """Traite une vidéo ; renvoie (lignes du manifest image, statut)."""
    s = _settings
    video_path = Path(s["raw_dir"]) / row["filepath"]
    rel_dir = Path("faces") / row["method"] / row["video_id"]
    out_dir = Path(s["interim_dir"]) / rel_dir
    done_file = out_dir / "_done.json"
    if done_file.is_file() and not s["overwrite"]:
        return json.loads(done_file.read_text(encoding="utf-8")), "deja_traitee"
    if not video_path.is_file():
        return [], "absente"

    cap = cv2.VideoCapture(str(video_path))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    targets = frame_indices(n_frames, int(s["frames_per_video"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, target_set = [], set(targets)
    last = targets[-1] if targets else -1
    # Lecture séquentielle (grab) : plus fiable que le positionnement direct sur du H.264
    for idx in range(last + 1):
        if not cap.grab():
            break
        if idx not in target_set:
            continue
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            continue
        box = detect_face(frame)
        if box is None and s["fallback"] == "skip":
            continue
        crop = square_crop(frame, box, float(s["margin"]))
        crop = cv2.resize(crop, (s["image_size"], s["image_size"]), interpolation=cv2.INTER_AREA)
        name = f"{idx:05d}.jpg"
        cv2.imwrite(str(out_dir / name), crop, [cv2.IMWRITE_JPEG_QUALITY, int(s["jpeg_quality"])])
        rows.append({"filepath": (rel_dir / name).as_posix(), "label": int(row["label"]),
                     "method": row["method"], "video_id": row["video_id"], "video": row["filepath"],
                     "frame_idx": idx, "face_found": int(box is not None)})
    cap.release()
    done_file.write_text(json.dumps(rows), encoding="utf-8")
    return rows, "ok" if rows else "aucune_image"


def main() -> None:
    parser = argparse.ArgumentParser(description="Extraction des visages FaceForensics++")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "video.yaml")
    parser.add_argument("--splits", nargs="+", default=None, help="défaut : toutes les partitions")
    parser.add_argument("--only-existing", action="store_true", help="ignorer les vidéos absentes")
    parser.add_argument("--workers", type=int, default=None, help="processus parallèles (défaut : nb de CPU)")
    parser.add_argument("--overwrite", action="store_true", help="refaire les vidéos déjà traitées")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data, faces = cfg["data"], cfg["faces"]
    interim_dir = ROOT / data["interim_dir"]
    model_path = ROOT / faces["detector_model"]
    ensure_detector(model_path, faces["detector_url"])

    settings = {"raw_dir": str(ROOT / data["raw_dir"]), "interim_dir": str(interim_dir),
                "detector_model": str(model_path), "overwrite": args.overwrite,
                "frames_per_video": int(faces["frames_per_video"]), "image_size": int(faces["image_size"]),
                "margin": float(faces["margin"]), "score_threshold": float(faces["score_threshold"]),
                "fallback": faces["fallback"], "jpeg_quality": int(faces["jpeg_quality"])}
    workers = args.workers or os.cpu_count() or 1

    for split in args.splits or data["splits"]:
        videos = pd.read_csv(ROOT / data["processed_dir"] / f"videos_{split}.csv", dtype={"video_id": str})
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(settings,)) as pool:
            results = list(pool.map(process_video, videos.to_dict("records"), chunksize=4))

        statuses = pd.Series([status for _, status in results]).value_counts().to_dict()
        if statuses.get("absente") and not args.only_existing:
            raise FileNotFoundError(f"{split} : {statuses['absente']} vidéos absentes "
                                    "(relancer avec --only-existing pour les ignorer)")
        rows = [r for video_rows, _ in results for r in video_rows]
        frames = pd.DataFrame(rows, columns=["filepath", "label", "method", "video_id", "video",
                                             "frame_idx", "face_found"])
        frames.to_csv(interim_dir / f"frames_{split}.csv", index=False, lineterminator="\n")

        n_videos = frames["video"].nunique()
        face_rate = frames["face_found"].mean() if len(frames) else float("nan")
        print(f"{split:5s}: {n_videos} vidéos -> {len(frames)} visages | "
              f"visage détecté {face_rate:.1%} | statuts {statuses}")
        if statuses.get("aucune_image"):
            print(f"  ATTENTION : {statuses['aucune_image']} vidéos sans aucune image exploitable")
    print(f"Manifests image : {interim_dir}/frames_<split>.csv")


if __name__ == "__main__":
    main()
