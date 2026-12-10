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
cifake-cnn/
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
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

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

## Feuille de route
- [x] Phase 0 — Préparation des données + splits
- [x] Phase 1 — CNN baseline
- [x] Phase 2 — Pipeline d'entraînement (Dataset, transforms, train.py, notebook Colab)
- [x] Phase 3 — Entraînement (Colab GPU)
- [x] Phase 4 — Évaluation (precision/recall/F1, matrice de confusion)
- [ ] Phase 5 — Amélioration (augmentation, transfer learning)
- [ ] Phase 6 — Publication GitHub & reproductibilité

## Reproductibilité
- Seed fixée dans `configs/config.yaml`
- Splits figés dans `data/processed/`
- Journal des choix : `docs/journal.md`
