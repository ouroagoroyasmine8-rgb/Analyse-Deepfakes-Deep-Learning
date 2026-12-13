# Analyse-Deepfakes-Deep-Learning

Ce projet consiste à entraîner un modèle de deep learning (CNN, Vision Transformer, ou architecture spécialisée comme XceptionNet) capable de classifier des images comme "réelles" ou "générées/manipulées", en s'appuyant sur des artefacts visuels subtils (textures, fréquences, incohérences de pixels) souvent invisibles à l'œil nu.

Notre équipe compare deux approches sur le dataset **CIFAKE** : un **CNN** (PyTorch) et un **Vision Transformer** (ViT).

## Dataset : CIFAKE
- `train/REAL` : 50 000 images
- `train/FAKE` : 50 000 images
- `test/REAL` : 10 000 images
- `test/FAKE` : 10 000 images
- Images RGB 32x32 (JPEG)

Source : Kaggle (CIFAKE). Les données ne sont **pas** versionnées (voir `.gitignore`).

## Structure du projet
```
Analyse-Deepfakes-Deep-Learning/
├─ configs/        # hyperparamètres
├─ data/           # raw non versionné ; processed = splits CSV versionnés
├─ notebooks/      # exploration & expériences
├─ src/            # code réutilisable (data, models, training, utils)
├─ outputs/        # checkpoints, figures, logs (non versionné)
├─ docs/           # journal de bord & notes
└─ requirements.txt
```

## Installation
```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Données
Les images CIFAKE ne sont pas dans le dépôt. Pour les télécharger (compte Kaggle requis) :
```python
import kagglehub
path = kagglehub.dataset_download("birdy654/cifake-real-and-ai-generated-synthetic-images")
```
Copier ensuite les dossiers `train/` et `test/` dans `data/raw/` (on doit obtenir `data/raw/train/REAL`, `data/raw/train/FAKE`, etc.).
Les splits figés sont déjà dans `data/processed/` ; `python src/data/splits.py` les régénère à l'identique.

## Poids des modèles
Les poids entraînés sont dans la Release GitHub **v1.0** (onglet *Releases*) :
- `best_model_cnn.pth` : SimpleCNN, à charger avec `SimpleCNN().load_state_dict(torch.load(...))`
- `best_vit.pth` : ViT-Small/16 fine-tuné, à charger dans la classe `ViTCifake` du notebook 03

## Reproduire les résultats
```bash
python src/utils/sanity_check.py                       # vérifie les données
python src/training/train.py --smoke                   # essai express (CPU)
python src/training/evaluate.py --checkpoint best_model_cnn.pth --split test
python src/utils/compare_models.py --cnn results/cnn/predictions_test_cnn.csv --vit results/vit/predictions_test_vit.csv
```
ViT : `notebooks/03_vit_finetune_colab.ipynb` (Colab GPU). Robustesse : `notebooks/06_robustness_colab.ipynb`, protocole dans `docs/robustness_protocol.md`.

## Workflow
1. **Local (VS Code)** : préparation des données, split train/val/test, exploration, petit test CPU.
2. **Colab** : entraînement complet sur GPU via `notebooks/02_train_colab.ipynb` (données depuis Google Drive, checkpoints sauvegardés sur Drive).
3. **GitHub** : code, configs et documentation uniquement.

## Résultats — CNN (test, 20 000 images jamais vues)
| Métrique | Valeur |
|---|---|
| Accuracy | 0.9608 |
| Precision (FAKE) | 0.9581 |
| Recall (FAKE) | 0.9638 |
| F1 (FAKE) | 0.9610 |
| ROC-AUC | 0.9926 |

Matrice de confusion :
```
            Prédit REAL  Prédit FAKE
Réel REAL        9579          421
Réel FAKE         362         9638
```

Validation accuracy 0.9597 / Test 0.9608 → bonne généralisation (pas d'overfitting notable).

## Résultats — ViT-Small/16 (test, 20 000 images jamais vues)
| Métrique | Valeur |
|---|---|
| Accuracy | 0.99215 |
| Precision (FAKE) | 0.9910 |
| Recall (FAKE) | 0.9933 |
| F1 (FAKE) | 0.9922 |
| ROC-AUC | 0.9997 |

## Comparaison CNN vs ViT
| Métrique | CNN | ViT | Écart |
|---|---|---|---|
| Accuracy | 0.96085 | **0.99215** | +0.0313 |
| Precision (FAKE) | 0.9581 | **0.9910** | +0.0329 |
| Recall (FAKE) | 0.9638 | **0.9933** | +0.0295 |
| F1 (FAKE) | 0.9610 | **0.9922** | +0.0312 |
| ROC-AUC | 0.9926 | **0.9997** | +0.0071 |

Le ViT l'emporte sur toutes les métriques (~5× moins d'erreurs) grâce au transfert learning,
au prix d'un modèle bien plus lourd (21,7 M vs 0,62 M de paramètres).
Rapport détaillé : [`docs/comparaison_cnn_vit.md`](docs/comparaison_cnn_vit.md).

## Extension audio : ASVspoof 2019 LA (voix réelle / voix synthétique)
Détection de deepfakes **audio** (la vidéo viendra plus tard). La partie image ci-dessus est inchangée.

- **Données** : ASVspoof 2019, partie **LA** ([Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/3336),
  `LA.zip`, 7,64 Go, licence ODC-By 1.0), extraite dans `data/raw/audio/` (jamais commitée).
  Partitions officielles conservées : train 25 380 / dev 24 844 / eval 71 237 fichiers, ~9 FAKE pour 1 REAL.
- **Labels** : 0 = REAL (bonafide), 1 = FAKE (spoof), comme pour les images.
- **Baseline** : mono 16 kHz, 4 s (coupe ou répétition), log-mel 80 bandes, petit CNN (4 blocs + pooling
  adaptatif, ~98k paramètres), CrossEntropy **pondérée** par classe.
- **Métriques** : **EER** (principale), ROC-AUC, F1, matrice de confusion, EER par attaque.
  Seuil choisi sur **dev** (point EER), réutilisé tel quel sur eval.
- **Config** : `configs/audio.yaml` (seed, prétraitement, hyperparamètres).

Fichiers : `src/data/audio_splits.py`, `src/data/audio_dataset.py`, `src/models/audio_cnn.py`,
`src/utils/audio_metrics.py`, `src/training/train_audio.py`, `src/training/evaluate_audio.py`,
`notebooks/04_train_audio_colab.ipynb`.

```bash
python src/data/audio_splits.py                              # manifests data/processed/audio/*.csv
python src/training/train_audio.py --smoke                   # test CPU rapide
python src/training/evaluate_audio.py --split dev --smoke    # seuil choisi sur dev
python src/training/evaluate_audio.py --split eval --smoke   # seuil dev appliqué à eval
```
Entraînement complet : `notebooks/04_train_audio_colab.ipynb` sur Colab (GPU). À la première session, le notebook
télécharge lui-même `LA.zip` depuis Edinburgh DataShare, vérifie son MD5 et le conserve dans
`MyDrive/asvspoof2019/LA.zip` (8 Go libres nécessaires sur Drive) ; rien à téléverser. Sorties audio séparées : `outputs/{checkpoints,logs,figures}/audio/`.

## Extension vidéo : FaceForensics++ c23 (visage réel / visage manipulé)
- **Données** : [FaceForensics++](https://github.com/ondyari/FaceForensics), compression **c23**, accès sur
  formulaire officiel. Vidéos originales + 4 méthodes (Deepfakes, Face2Face, FaceSwap, NeuralTextures),
  dans `data/raw/video/` (jamais commitées).
  Partitions **officielles** : train 3 600 / val 700 / test 700 vidéos (720 / 140 / 140 identités, 1 REAL pour 4 FAKE).
- **Labels** : 0 = REAL (original), 1 = FAKE (manipulée).
- **Prétraitement** : 16 images réparties sur chaque vidéo, visage détecté avec YuNet (OpenCV), recadrage
  carré + 30 % de marge, 224x224 -> `data/interim/video/` (non versionné).
- **Modèle** : EfficientNet-B0 pré-entraîné ImageNet (torchvision), tête à 2 classes, CrossEntropy pondérée.
  Score vidéo = moyenne des `prob_fake` de ses visages.
- **Métriques au niveau vidéo** : ROC-AUC, EER, F1, matrice de confusion, AUC/EER par méthode.
  Seuil choisi sur **val**, réutilisé tel quel sur test.
- **Config** : `configs/video.yaml`.

Fichiers : `src/data/video_splits.py`, `src/data/video_faces.py`, `src/data/video_dataset.py`,
`src/models/video_cnn.py`, `src/training/train_video.py`, `src/training/evaluate_video.py`,
`notebooks/05_train_video_colab.ipynb`.

```bash
python src/data/video_splits.py                       # manifests data/processed/video/videos_*.csv
python src/data/video_faces.py --only-existing        # visages des vidéos présentes
python src/training/train_video.py --smoke            # test CPU rapide
python src/training/evaluate_video.py --split val --smoke
python src/training/evaluate_video.py --split test --smoke
```
Entraînement complet : `notebooks/05_train_video_colab.ipynb` (téléchargement c23, extraction des visages,
entraînement GPU). Sorties séparées : `outputs/{checkpoints,logs,figures}/video/`.

## Feuille de route
- [x] Phase 0 — Préparation des données + splits
- [x] Phase 1 — CNN baseline
- [x] Phase 2 — Pipeline d'entraînement (Dataset, transforms, train.py, notebook Colab)
- [x] Phase 3 — Entraînement (Colab GPU)
- [x] Phase 4 — Évaluation (precision/recall/F1, matrice de confusion)
- [x] Phase 5 — Transfer learning (ViT-Small/16)
- [ ] Phase 5b — Robustesse (JPEG, flou, bruit, réduction), démo, Grad-CAM
- [ ] Phase 6 — Publication GitHub & reproductibilité

## Reproductibilité
- Seed fixée dans `configs/config.yaml`
- Splits figés dans `data/processed/`
- Journal des choix : `docs/journal.md`
