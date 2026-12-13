"""Démo interactive pour la soutenance : « lequel est le faux ? ».

On tire au hasard un échantillon REAL et un échantillon FAKE dans le jeu de TEST (jamais vu à
l'entraînement), dans un ordre aléatoire. Le modèle donne sa probabilité FAKE pour chacun,
puis on révèle la réponse. On peut aussi déposer ses propres fichiers.

    python src/demo/app.py            # ouvre http://127.0.0.1:7860 dans le navigateur

Modèles utilisés (ils doivent déjà être entraînés) :
- images : outputs/checkpoints/genimage/best_vit_genimage.pth (ViT 224x224, Tiny-GenImage) si présent,
           sinon le modèle CIFAKE : outputs/checkpoints/best_vit.pth (ViT) ou best_model.pth (CNN) ;
- audio  : outputs/checkpoints/audio/best_audio_cnn.pth + seuil de
           outputs/logs/audio/threshold_dev.json (choisi sur dev).
"""

from __future__ import annotations

import argparse
import html
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from src.data.audio_dataset import fix_length
from src.data.genimage_dataset import uniformise
from src.data.transforms import build_transforms
from src.models.audio_cnn import build_audio_model
from src.models.cnn import SimpleCNN

VIT_NAME = "vit_small_patch16_224.augreg_in21k_ft_in1k"   # même modèle que le notebook 03
IMAGE_SIZE = 32                                          # taille des images CIFAKE
NOMS = {0: "REAL", 1: "FAKE"}


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def fmt(p: float, digits: int = 2) -> str:
    """Nombre au format français, ex. 0,97."""
    return f"{p:.{digits}f}".replace(".", ",")


# --------------------------------------------------------------------------- images
class ViTCifake(torch.nn.Module):
    """Même enveloppe que dans le notebook 03 : les clés du checkpoint commencent par « vit. »."""

    def __init__(self, vit: torch.nn.Module, img_size: int = 224) -> None:
        super().__init__()
        self.vit = vit
        self.img_size = img_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bicubic", align_corners=False)
        return self.vit(x)


def uncertain_band(threshold: float) -> tuple[float, float]:
    """Zone « Incertain » autour du seuil : de 60 % du seuil à 40 % de l'écart restant vers 1.
    Avec un seuil de 0,50 : de 0,30 à 0,70."""
    return 0.6 * threshold, threshold + 0.4 * (1 - threshold)


GENERATOR_NAMES = {"SD15": "Stable Diffusion 1.5", "SD21": "Stable Diffusion 2.1", "SDXL": "Stable Diffusion XL",
                   "SD3": "Stable Diffusion 3", "DALLE3": "DALL·E 3", "MJ6": "Midjourney v6",
                   "Midjourney": "Midjourney v5"}


class GenImageDetector:
    """ViT-Small/16 fine-tuné en 224x224 (src/training/train_genimage.py), sur Tiny-GenImage seul
    (configs/genimage.yaml) ou sur le jeu combiné GenImage + Defactify + Unsplash (configs/mix.yaml)."""

    kind = "genimage"
    name = "ViT-Small/16 (224×224)"

    def __init__(self, config: str) -> None:
        import timm
        from torchvision import transforms as T

        cfg = load_yaml(ROOT / "configs" / config)
        ckpt = ROOT / cfg["outputs"]["checkpoint_dir"] / "best_vit_genimage.pth"
        thr_file = ROOT / cfg["outputs"]["log_dir"] / "threshold_val.json"
        self.net = timm.create_model(cfg["model"]["name"], pretrained=False, num_classes=2)
        self.net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        self.net.eval()
        size, stored = int(cfg["data"]["image_size"]), int(cfg["data"]["stored_size"])
        self.stored = stored
        self.transform = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size),
                                    T.ToTensor(), T.Normalize(self.net.pretrained_cfg["mean"],
                                                              self.net.pretrained_cfg["std"])])
        self.threshold = float(json.loads(thr_file.read_text(encoding="utf-8"))["threshold"])
        self.raw_dir = ROOT / cfg["data"]["raw_dir"]
        self.test = pd.read_csv(ROOT / cfg["data"]["processed_dir"] / "test.csv")
        n = f"{len(self.test):,}".replace(",", " ")
        if config == "mix.yaml":
            self.data_label = f"test combiné GenImage + Defactify + Unsplash, {n} images jamais vues"
            self.about = ("Le modèle a appris sur 12 générateurs, dont DALL·E 3, Midjourney v6, SDXL et "
                          "Stable Diffusion 3, et sur des photos réelles amateurs et professionnelles. "
                          "Des générateurs plus récents peuvent encore le tromper : un résultat « Incertain » "
                          "est une réponse honnête.")
        else:
            self.data_label = f"test Tiny-GenImage, {n} images jamais vues"
            self.about = ("Le modèle a appris sur 7 générateurs (Midjourney, Stable Diffusion, ADM, GLIDE, BigGAN…). "
                          "Les générateurs plus récents peuvent le tromper : un résultat « Incertain » "
                          "est une réponse honnête.")

    @torch.no_grad()
    def prob_fake(self, image: Image.Image) -> float:
        # Même préparation qu'à l'entraînement : côté court à 256 px puis recadrage central
        x = self.transform(uniformise(image, self.stored)).unsqueeze(0)
        return float(torch.softmax(self.net(x), dim=1)[0, 1])

    def display(self, image: Image.Image) -> Image.Image:
        return image.convert("RGB")

    @staticmethod
    def detail(item: dict) -> str:
        gen = str(item.get("generator", ""))
        if gen.startswith("Real"):
            source = gen.split("-", 1)[1] if "-" in gen else "ImageNet"
            return f"photo réelle ({source})"
        return f"générée par {GENERATOR_NAMES.get(gen, gen)}"


class CifakeDetector:
    """Modèle CIFAKE (32x32), utilisé si le modèle Tiny-GenImage n'est pas disponible."""

    kind = "cifake"
    threshold = 0.5   # seuil utilisé pour les résultats image du rapport
    data_label = "test CIFAKE, 20 000 images jamais vues"

    def __init__(self, ckpt_dir: Path) -> None:
        vit_path, cnn_path = ckpt_dir / "best_vit.pth", ckpt_dir / "best_model.pth"
        if vit_path.is_file():
            import timm  # importé seulement si le ViT est présent

            vit = timm.create_model(VIT_NAME, pretrained=False, num_classes=2)
            mean, std = tuple(vit.pretrained_cfg["mean"]), tuple(vit.pretrained_cfg["std"])
            self.net, self.name, path = ViTCifake(vit), "ViT-Small/16", vit_path
        elif cnn_path.is_file():
            mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)   # normalisation du CNN (transforms.py)
            self.net, self.name, path = SimpleCNN(num_classes=2), "CNN", cnn_path
        else:
            raise FileNotFoundError(
                f"Aucun modèle image dans {ckpt_dir} : y placer best_vit.pth (ViT) ou best_model.pth (CNN)."
            )
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.net.eval()
        self.transform = build_transforms(train=False, mean=mean, std=std)
        cfg = load_yaml(ROOT / "configs" / "config.yaml")
        self.raw_dir = ROOT / cfg["data"]["raw_dir"]
        self.test = pd.read_csv(ROOT / cfg["data"]["processed_dir"] / "test.csv")

    @torch.no_grad()
    def prob_fake(self, image: Image.Image) -> float:
        image = image.convert("RGB")
        if image.size != (IMAGE_SIZE, IMAGE_SIZE):
            # Le modèle a été entraîné sur du 32x32 : une image déposée est réduite à cette taille
            image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
        x = self.transform(image).unsqueeze(0)
        return float(torch.softmax(self.net(x), dim=1)[0, 1])

    def display(self, image: Image.Image) -> Image.Image:
        # Agrandie pour l'écran (32x32 serait illisible) ; le modèle analyse l'original
        return image.convert("RGB").resize((288, 288), Image.NEAREST)

    @staticmethod
    def detail(item: dict) -> str:
        return "photo CIFAR-10" if int(item["label"]) == 0 else "Stable Diffusion"


# Modèle image retenu après comparaison (src/training/compare_models.py), puis les replis
IMAGE_MODELS = {"mix": "mix.yaml", "genimage": "genimage.yaml"}
DEFAULT_IMAGE_MODEL = "mix"


def load_image_detector(choice: str = "auto") -> GenImageDetector | CifakeDetector:
    order = [DEFAULT_IMAGE_MODEL, *[m for m in IMAGE_MODELS if m != DEFAULT_IMAGE_MODEL]] if choice == "auto" else [choice]
    for name in order:
        if name == "cifake":
            break
        cfg = load_yaml(ROOT / "configs" / IMAGE_MODELS[name])
        needed = [ROOT / cfg["outputs"]["checkpoint_dir"] / "best_vit_genimage.pth",
                  ROOT / cfg["outputs"]["log_dir"] / "threshold_val.json",
                  ROOT / cfg["data"]["processed_dir"] / "test.csv"]
        if all(p.is_file() for p in needed):
            return GenImageDetector(IMAGE_MODELS[name])
    return CifakeDetector(ROOT / "outputs" / "checkpoints")


# --------------------------------------------------------------------------- audio
class AudioDetector:
    def __init__(self, cfg: dict) -> None:
        out = cfg["outputs"]
        ckpt = ROOT / out["checkpoint_dir"] / "best_audio_cnn.pth"
        thr_file = ROOT / out["log_dir"] / "threshold_dev.json"
        if not ckpt.is_file() or not thr_file.is_file():
            raise FileNotFoundError(
                f"Modèle audio incomplet : il faut {ckpt} et {thr_file} "
                "(train_audio.py puis evaluate_audio.py --split dev)."
            )
        self.net = build_audio_model(cfg)
        self.net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        self.net.eval()
        self.threshold = float(json.loads(thr_file.read_text(encoding="utf-8"))["threshold"])
        self.sample_rate = int(cfg["data"]["sample_rate"])
        self.num_samples = int(round(self.sample_rate * float(cfg["data"]["clip_seconds"])))
        metrics = ROOT / out["log_dir"] / "metrics_audio_eval.json"
        self.eer_eval = json.loads(metrics.read_text(encoding="utf-8")).get("eer") if metrics.is_file() else None

    @torch.no_grad()
    def prob_fake(self, path: str) -> float:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        wave = torch.from_numpy(data.mean(axis=1))
        if sr != self.sample_rate:
            # Fichier déposé par l'utilisateur : on le ramène à 16 kHz comme ASVspoof
            import torchaudio.functional as AF

            wave = AF.resample(wave, sr, self.sample_rate)
        wave = fix_length(wave.numpy(), self.num_samples, random_crop=False)
        x = torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32)).unsqueeze(0)
        return float(torch.softmax(self.net(x), dim=1)[0, 1])


# --------------------------------------------------------------------------- tirage
def draw_pair(frame: pd.DataFrame, rng: random.Random) -> list[dict]:
    """Un REAL et un FAKE au hasard, dans un ordre aléatoire (A puis B)."""
    pair = [frame[frame.label == lab].sample(1, random_state=rng.randrange(2**31)).iloc[0].to_dict()
            for lab in (0, 1)]
    rng.shuffle(pair)
    return pair


# --------------------------------------------------------------------------- rendu HTML
def score_empty(text: str) -> str:
    return f'<div class="score score--empty"><p>{html.escape(text)}</p></div>'


def classify(p: float, threshold: float, band: tuple[float, float] | None = None) -> str:
    if band is not None and band[0] <= p < band[1]:
        return "INCERTAIN"
    return "FAKE" if p >= threshold else "REAL"


def score_html(p: float, threshold: float, truth: str | None = None,
               band: tuple[float, float] | None = None) -> str:
    """Bloc résultat d'un échantillon : probabilité, jauge avec le seuil, verdict, puis la réponse."""
    pred = classify(p, threshold, band)
    zone = ""
    if band is not None:
        zone = (f'<span class="meter__band" style="left:{100 * band[0]:.1f}%;'
                f'width:{100 * (band[1] - band[0]):.1f}%"></span>')
    label = "Incertain" if pred == "INCERTAIN" else f"Classé {pred}"
    legend = (f"incertain de {fmt(band[0])} à {fmt(band[1])} · seuil {fmt(threshold)}" if band is not None
              else f"seuil {fmt(threshold)}")
    rows = [
        '<div class="score">',
        '<div class="score__row"><span class="score__key">Probabilité FAKE</span>'
        f'<span class="score__val">{fmt(p)}</span></div>',
        f'<div class="meter" aria-hidden="true">{zone}<span class="meter__fill" style="width:{100 * p:.1f}%"></span>'
        f'<span class="meter__thr" style="left:{100 * threshold:.1f}%"></span></div>',
        f'<div class="score__row"><span class="verdict verdict--{pred.lower()}">{label}</span>'
        f'<span class="score__key">{legend}</span></div>',
    ]
    if truth is not None:
        rows.append(truth)
    rows.append("</div>")
    return "".join(rows)


def truth_html(label: int, p: float, threshold: float, detail: str = "",
               band: tuple[float, float] | None = None) -> str:
    pred = classify(p, threshold, band)
    note = f' <span class="truth__detail">{html.escape(detail)}</span>' if detail else ""
    if pred == "INCERTAIN":
        status = '<span class="truth__detail">le modèle n’a pas tranché</span>'
    elif (pred == "FAKE") == bool(label):
        status = '<span class="truth__ok">correct</span>'
    else:
        status = '<span class="truth__ko">erreur</span>'
    return f'<div class="truth">Réponse : <b>{NOMS[label]}</b>{note} · {status}</div>'


def summary_html(text: str, tone: str = "muted") -> str:
    return f'<div class="summary summary--{tone}">{text}</div>'


def suspect_of(probs: list[float]) -> int:
    return 0 if probs[0] >= probs[1] else 1


# --------------------------------------------------------------------------- style
THEME = gr.themes.Base(
    font=["Segoe UI", "system-ui", "-apple-system", "Arial", "sans-serif"],
    font_mono=["Consolas", "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_sm,
    spacing_size=gr.themes.sizes.spacing_md,
    text_size=gr.themes.sizes.text_md,
).set(
    body_background_fill="#F6F5F1",
    body_text_color="#13202E",
    body_text_color_subdued="#5F6673",
    block_background_fill="#FDFCFA",
    block_border_color="#DCD8CE",
    block_border_width="1px",
    block_shadow="none",
    block_radius="4px",
    block_label_background_fill="#FDFCFA",
    button_border_width="1px",
    block_label_text_color="#5F6673",
    block_label_border_width="0px",
    block_title_text_color="#13202E",
    border_color_primary="#DCD8CE",
    color_accent="#13202E",
    color_accent_soft="#ECEAE4",
    input_background_fill="#FDFCFA",
    shadow_drop="none",
    shadow_drop_lg="none",
    button_large_radius="4px",
    button_medium_radius="4px",
    button_small_radius="4px",
    button_medium_text_weight="600",
    button_large_text_weight="600",
    button_transition="background-color 120ms ease, border-color 120ms ease",
    button_primary_background_fill="#13202E",
    button_primary_background_fill_hover="#26384D",
    button_primary_border_color="#13202E",
    button_primary_text_color="#F6F5F1",
    button_secondary_background_fill="#FDFCFA",
    button_secondary_background_fill_hover="#EFEDE7",
    button_secondary_border_color="#BFBAAE",
    button_secondary_text_color="#13202E",
)

CSS = """
.gradio-container { max-width: 1080px !important; margin: 0 auto !important; padding-top: 32px !important; }
footer { display: none !important; }

/* En-tête : titre sobre, une ligne d'explication, un filet */
.hdr { display: flex; justify-content: space-between; align-items: flex-end; gap: 32px;
       padding-bottom: 20px; border-bottom: 1px solid #DCD8CE; margin-bottom: 8px; }
.hdr > div { flex: 0 0 auto; }
.hdr h1 { white-space: nowrap; font-size: 26px; font-weight: 600; letter-spacing: -0.01em; margin: 0; color: #13202E; }
.hdr .kicker { font-size: 12px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
               color: #B5501C; margin: 0 0 6px; }
.hdr .lede { font-size: 14px; color: #5F6673; margin: 0; max-width: 420px; text-align: right; line-height: 1.5; }

/* Ligne d'information sur le modèle */
.meta { display: flex; flex-wrap: wrap; gap: 0 24px; font-size: 13px; color: #5F6673; margin: 4px 0 4px; }
.meta b { color: #13202E; font-weight: 600; }

/* Résultat d'un échantillon */
.score { border-top: 1px solid #DCD8CE; padding: 14px 2px 4px; font-size: 14px; color: #13202E; }
.score--empty p { margin: 0; color: #8A909A; font-size: 13px; }
.score__row { display: flex; justify-content: space-between; align-items: baseline; }
.score__key { color: #5F6673; font-size: 13px; }
.score__val { font-size: 28px; font-weight: 600; font-variant-numeric: tabular-nums; letter-spacing: -0.01em; }
.meter { position: relative; height: 6px; background: #E8E5DE; margin: 10px 0 12px; }
.meter__band { position: absolute; top: 0; bottom: 0; background: #D9D3C3; }
.meter__fill { position: absolute; left: 0; top: 0; bottom: 0; background: #13202E; transition: width 360ms ease-out; }
.meter__thr { position: absolute; top: -5px; width: 2px; height: 16px; background: #B5501C; }
.verdict { font-size: 13px; font-weight: 600; letter-spacing: 0.04em; padding: 3px 8px; border: 1px solid; }
.verdict--fake { color: #B5501C; border-color: #B5501C; }
.verdict--real { color: #2A63A8; border-color: #2A63A8; }
.verdict--incertain { color: #5F6673; border-color: #8A909A; border-style: dashed; }
.truth { margin-top: 12px; padding-top: 10px; border-top: 1px dashed #DCD8CE; font-size: 14px; }
.truth__detail { color: #5F6673; }
.truth__ok { color: #2F6B3A; font-weight: 600; }
.truth__ko { color: #A12C2C; font-weight: 600; }

/* Phrase de synthèse sous les boutons */
.summary { font-size: 15px; line-height: 1.5; padding: 12px 0 0; color: #13202E; }
.summary--muted { color: #5F6673; }
.summary b { font-weight: 600; }

/* Onglets : soulignement fin plutôt que pastilles */
button[role="tab"] { font-weight: 600 !important; }
"""

# La palette est pensée pour un fond clair : on force le thème clair de Gradio,
# même si le système est en mode sombre (paramètre d'URL officiel __theme=light).
FORCE_LIGHT = """
() => {
  const url = new URL(window.location.href);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.href);
  }
}
"""

HEADER = """
<div class="hdr">
  <div>
    <p class="kicker">Projet deep learning · démonstration</p>
    <h1>Détection de deepfakes</h1>
  </div>
  <p class="lede">Deux échantillons : l’un est authentique, l’autre a été généré.
  Le modèle doit désigner le faux.</p>
</div>
"""


# --------------------------------------------------------------------------- interface
def build_app(seed: int | None, image_model: str = "auto") -> gr.Blocks:
    rng = random.Random(seed)
    aud_cfg = load_yaml(ROOT / "configs" / "audio.yaml")
    aud_raw = ROOT / aud_cfg["data"]["raw_dir"]
    aud_test = pd.read_csv(ROOT / aud_cfg["data"]["processed_dir"] / "eval.csv")

    images = load_image_detector(image_model)
    img_raw, img_test = images.raw_dir, images.test
    # Zone « Incertain » seulement pour le modèle Tiny-GenImage (pensé pour des photos quelconques)
    img_band = uncertain_band(images.threshold) if images.kind == "genimage" else None
    audio = AudioDetector(aud_cfg)

    def analyse(probs: list[float], threshold: float, noun: str, band=None) -> list[str]:
        s = "AB"[suspect_of(probs)]
        return [score_html(p, threshold, band=band) for p in probs] + [
            summary_html(f"Le modèle désigne <b>{noun} {s}</b> comme le faux "
                         f"(probabilité FAKE la plus élevée).", "ink")]

    def reveal(pair, probs, threshold: float, noun: str, detail=None, band=None) -> list[str]:
        if not pair:
            msg = "Échantillons déposés à la main : la réponse n’est pas connue."
            return [gr.skip(), gr.skip(), summary_html(msg)]
        if probs is None:
            return [gr.skip(), gr.skip(), summary_html("Lancez d’abord l’analyse.")]
        blocks = [score_html(p, threshold, truth_html(int(it["label"]), p, threshold,
                                                      detail(it) if detail else "", band), band)
                  for it, p in zip(pair, probs)]
        fake = "AB"[0 if int(pair[0]["label"]) == 1 else 1]
        found = suspect_of(probs) == "AB".index(fake)
        verdict = "trouvé" if found else "manqué"
        return blocks + [summary_html(f"Le faux était <b>{noun} {fake}</b> : {verdict}.", "ink")]

    # ----- images
    def img_draw():
        pair = draw_pair(img_test, rng)
        big = [images.display(Image.open(img_raw / it["filepath"])) for it in pair]
        wait = score_empty("Pas encore analysé")
        return big[0], big[1], pair, None, wait, wait, summary_html("Nouveau tirage prêt. Lancez l’analyse.")

    def img_analyse(a, b, pair):
        if pair:
            inputs = [Image.open(img_raw / it["filepath"]) for it in pair]
        elif a is not None and b is not None:
            inputs = [a, b]
        else:
            return None, gr.skip(), gr.skip(), summary_html("Il faut deux images : faites un tirage ou déposez-en deux.")
        probs = [images.prob_fake(im) for im in inputs]
        return [probs] + analyse(probs, images.threshold, "l’image", img_band)

    def img_reveal(pair, probs):
        return reveal(pair, probs, images.threshold, "l’image", images.detail, img_band)

    # ----- une seule image (photos trouvées sur internet, prises au téléphone…)
    def one_analyse(image):
        if image is None:
            return score_empty("Déposez une image pour lancer l’analyse.")
        return score_html(images.prob_fake(image), images.threshold, band=img_band)

    # ----- audio
    def aud_draw():
        pair = draw_pair(aud_test, rng)
        paths = [str(aud_raw / it["filepath"]) for it in pair]
        wait = score_empty("Pas encore analysé")
        return paths[0], paths[1], pair, None, wait, wait, summary_html("Nouveau tirage prêt. Écoutez, puis lancez l’analyse.")

    def aud_analyse(a, b, pair):
        paths = [str(aud_raw / it["filepath"]) for it in pair] if pair else [a, b]
        if any(p is None for p in paths):
            return None, gr.skip(), gr.skip(), summary_html("Il faut deux voix : faites un tirage ou déposez deux fichiers.")
        probs = [audio.prob_fake(p) for p in paths]
        return [probs] + analyse(probs, audio.threshold, "la voix")

    def aud_reveal(pair, probs):
        def detail(it):
            return "voix humaine" if it["attack_id"] == "bonafide" else f"attaque {it['attack_id']}, non vue à l’entraînement"
        return reveal(pair, probs, audio.threshold, "la voix", detail)

    def forget():
        # Un fichier déposé à la main remplace le tirage : la réponse n'est plus connue
        empty = score_empty("Pas encore analysé")
        return None, None, empty, empty, summary_html("Fichier déposé. Lancez l’analyse.")

    start_img = summary_html("Faites un tirage pour commencer, ou déposez deux images.")
    start_aud = summary_html("Faites un tirage pour commencer, ou déposez deux fichiers audio.")
    none_yet = score_empty("Aucun échantillon")
    eer = f"<span>EER sur eval : <b>{fmt(100 * audio.eer_eval)} %</b></span>" if audio.eer_eval is not None else ""

    with gr.Blocks(title="Détection de deepfakes · démo") as app:
        gr.HTML(HEADER)
        with gr.Tabs():
            with gr.Tab("Images"):
                gr.HTML(f'<div class="meta"><span>Modèle : <b>{images.name}</b></span>'
                        f'<span>Données : {images.data_label}</span>'
                        f'<span>Seuil (choisi sur validation) : <b>{fmt(images.threshold)}</b></span></div>')
                pair_i, probs_i = gr.State(None), gr.State(None)
                with gr.Row(equal_height=True):
                    with gr.Column():
                        a_i = gr.Image(label="Échantillon A", type="pil", height=300, sources=["upload"], buttons=[])
                        res_a_i = gr.HTML(none_yet)
                    with gr.Column():
                        b_i = gr.Image(label="Échantillon B", type="pil", height=300, sources=["upload"], buttons=[])
                        res_b_i = gr.HTML(none_yet)
                with gr.Row():
                    draw_i = gr.Button("Nouveau tirage", variant="secondary")
                    run_i = gr.Button("Analyser", variant="primary")
                    show_i = gr.Button("Révéler la réponse", variant="secondary")
                sum_i = gr.HTML(start_img)
                draw_i.click(img_draw, None, [a_i, b_i, pair_i, probs_i, res_a_i, res_b_i, sum_i])
                run_i.click(img_analyse, [a_i, b_i, pair_i], [probs_i, res_a_i, res_b_i, sum_i])
                show_i.click(img_reveal, [pair_i, probs_i], [res_a_i, res_b_i, sum_i])
                for comp in (a_i, b_i):
                    comp.upload(forget, None, [pair_i, probs_i, res_a_i, res_b_i, sum_i])

            with gr.Tab("Votre image"):
                gr.HTML(f'<div class="meta"><span>Modèle : <b>{images.name}</b></span>'
                        '<span>Déposez n’importe quelle photo : elle est recadrée au centre puis analysée</span></div>')
                with gr.Row():
                    with gr.Column(scale=3):
                        one_in = gr.Image(label="Votre image", type="pil", height=380, sources=["upload", "clipboard"],
                                          buttons=[])
                    with gr.Column(scale=2):
                        one_out = gr.HTML(score_empty("Déposez une image pour lancer l’analyse."))
                        one_run = gr.Button("Analyser", variant="primary")
                        gr.HTML(f'<div class="summary summary--muted">'
                                f'{html.escape(getattr(images, "about", "Modèle CIFAKE : images 32×32 uniquement."))}</div>')
                one_run.click(one_analyse, one_in, one_out)
                one_in.upload(one_analyse, one_in, one_out)

            with gr.Tab("Audio"):
                gr.HTML('<div class="meta"><span>Modèle : <b>AudioCNN</b></span>'
                        '<span>Données : eval ASVspoof 2019 LA, attaques non vues</span>'
                        f'<span>Seuil (choisi sur dev) : <b>{fmt(audio.threshold)}</b></span>{eer}</div>')
                pair_a, probs_a = gr.State(None), gr.State(None)
                wave = gr.WaveformOptions(waveform_color="#B9B4A8", waveform_progress_color="#13202E",
                                          show_recording_waveform=False)
                with gr.Row(equal_height=True):
                    with gr.Column():
                        a_a = gr.Audio(label="Échantillon A", type="filepath", sources=["upload"],
                                       buttons=[], editable=False, waveform_options=wave)
                        res_a_a = gr.HTML(none_yet)
                    with gr.Column():
                        b_a = gr.Audio(label="Échantillon B", type="filepath", sources=["upload"],
                                       buttons=[], editable=False, waveform_options=wave)
                        res_b_a = gr.HTML(none_yet)
                with gr.Row():
                    draw_a = gr.Button("Nouveau tirage", variant="secondary")
                    run_a = gr.Button("Analyser", variant="primary")
                    show_a = gr.Button("Révéler la réponse", variant="secondary")
                sum_a = gr.HTML(start_aud)
                draw_a.click(aud_draw, None, [a_a, b_a, pair_a, probs_a, res_a_a, res_b_a, sum_a])
                run_a.click(aud_analyse, [a_a, b_a, pair_a], [probs_a, res_a_a, res_b_a, sum_a])
                show_a.click(aud_reveal, [pair_a, probs_a], [res_a_a, res_b_a, sum_a])
                for comp in (a_a, b_a):
                    comp.upload(forget, None, [pair_a, probs_a, res_a_a, res_b_a, sum_a])
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Démo : lequel est le faux ?")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--seed", type=int, default=None, help="pour rejouer les mêmes tirages")
    parser.add_argument("--no-browser", action="store_true", help="ne pas ouvrir le navigateur")
    parser.add_argument("--image-model", choices=["auto", "mix", "genimage", "cifake"], default="auto",
                        help="modèle image : auto = le modèle retenu, sinon les replis")
    args = parser.parse_args()
    build_app(args.seed, args.image_model).launch(server_name="127.0.0.1", server_port=args.port, inbrowser=not args.no_browser,
                                theme=THEME, css=CSS, js=FORCE_LIGHT, footer_links=[])


if __name__ == "__main__":
    main()
