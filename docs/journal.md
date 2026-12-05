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

## Session 3 — Pipeline PyTorch et modèle
- Notebook `notebooks/01_exploration.ipynb` (comptes, grille REAL/FAKE, stats pixels) exécuté et poussé.
- `src/data/transforms.py` : `build_transforms(train, mean, std, resize)` (flip en train seulement, ToTensor, Normalize).
- `src/data/dataset.py` : `CifakeDataset` -> `(image, label)`.
- `src/utils/sanity_check.py` : vérifie formes `(128,3,32,32)`, dtypes, normalisation `[-1,1]`, équilibre des classes. OK.
- `src/models/cnn.py` : `SimpleCNN` (3 blocs conv+pool, dense + dropout), 618 306 paramètres, sortie `(B,2)`.
- `src/training/train.py` : boucle train/val, Adam, CrossEntropy, sauvegarde du meilleur modèle, early stopping, historique CSV. Smoke test CPU OK.
- `notebooks/02_train_colab.ipynb` : clone repo, données depuis Google Drive (zip -> disque local), entraînement GPU, checkpoints/logs sur Drive.
- Décision : images partagées via Kaggle/Drive ; seuls les CSV de split sont versionnés.
- Prochaines étapes : lancer l'entraînement réel sur Colab, puis évaluation détaillée (precision/recall/F1, matrice de confusion, ROC-AUC).

## Session 4 — Entraînement et évaluation (CNN)
- Entraînement sur Colab (GPU T4) via `notebooks/02_train_colab.ipynb` ; données depuis Google Drive, checkpoints et logs sur Drive.
- Meilleure **validation accuracy : 0.9597**.
- Évaluation sur le **test** (20 000 images jamais vues) :
  - accuracy 0.9608, precision(FAKE) 0.9581, recall(FAKE) 0.9638, F1 0.9610, ROC-AUC 0.9926.
  - Matrice de confusion : TN=9579, FP=421, FN=362, TP=9638.
- Val ≈ Test → **bonne généralisation**, pas d'overfitting notable.
- `src/training/evaluate.py` ajouté (métriques, matrice de confusion, `predictions_<split>.csv` par image).
- `src/utils/compare_models.py` + `docs/comparison_protocol.md` pour comparer équitablement CNN vs ViT.
- Prochaines étapes : ViT de la binôme (mêmes splits/métriques), comparaison côte à côte, éventuelles améliorations.
