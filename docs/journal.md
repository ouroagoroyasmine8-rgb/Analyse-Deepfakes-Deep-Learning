# Journal de bord — CIFAKE-CNN

## Session 1 — Cadrage
- Dataset confirmé : **CIFAKE** (et non Celeb-DF).
  - train : 50k REAL + 50k FAKE
  - test : 10k REAL + 10k FAKE
  - images RGB 32x32 JPEG
- Framework : **PyTorch**
- Organisation : **hybride** (notebooks pour explorer/expérimenter, `src/*.py` pour le code réutilisable)
- Environnement local : Python 3.13, PyTorch **CPU**, pas de GPU NVIDIA → entraînement complet sur **Colab**.
- Décisions :
  - Split : garder le `test` Kaggle intact ; découper le `train` en train/val.
  - Ne jamais commiter `data/` ni `outputs/`.
- Prochaines étapes : copier les données dans `data/raw`, script de split reproductible, notebook d'exploration.

## Session 2 — Préparation des données
- Données brutes copiées dans `data/raw/` (train 50k+50k, test 10k+10k), intégrité vérifiée.
- Approche de partage choisie : **manifests CSV + téléchargement Kaggle** (pas d'images sur Git).
- `src/data/splits.py` génère `data/processed/{train,val,test}.csv` :
  - train = 90 000 (45k REAL / 45k FAKE)
  - val = 10 000 (5k / 5k), extrait du train Kaggle (stratifié, seed 42)
  - test = 20 000 (10k / 10k), test Kaggle intact
- Contrôles : 0 fuite entre splits, 0 fichier manquant, classes équilibrées.
- `.gitignore` ajusté pour versionner uniquement les CSV de `data/processed/`.
- `data/README.md` ajouté (procédure + checksum pour la binôme).
- Prochaines étapes : `Dataset` PyTorch + transforms, puis notebook d'exploration visuelle.
