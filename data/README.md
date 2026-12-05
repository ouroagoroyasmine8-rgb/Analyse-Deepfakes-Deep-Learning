# Données — CIFAKE

Ce dossier ne contient **que les manifests de split** (versionnés). Les images brutes
restent dans `data/raw/` (non versionné, voir `.gitignore`).

## 1. Récupérer le dataset
Télécharger **CIFAKE** depuis Kaggle, puis placer le contenu extrait ainsi :

```
data/raw/
├─ train/
│  ├─ REAL/   (50 000 images .jpg)
│  └─ FAKE/   (50 000 images .jpg)
└─ test/
   ├─ REAL/   (10 000 images .jpg)
   └─ FAKE/   (10 000 images .jpg)
```

Images : RGB 32x32 JPEG.

Référence archive (archive(1).zip) :
- SHA256 : `1839206C1462371F5C885EDA1660B448EA7ABF52EE81FCC71E5E4651A4A11389`

## 2. Générer les splits (identique pour tout le monde)
Depuis la racine du projet :

```bash
python src/data/splits.py
```

Cela produit :
- `data/processed/train.csv` (90 000)
- `data/processed/val.csv`   (10 000, extrait du train Kaggle)
- `data/processed/test.csv`  (20 000, test Kaggle intact)

Les CSV contiennent `filepath` (relatif à `data/raw/`) et `label` (0=REAL, 1=FAKE).
Ils sont **versionnés** : c'est ce qui garantit un split identique pour comparer CNN et ViT.
