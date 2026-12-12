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

## Session 5 — Extension audio (ASVspoof 2019 LA)
- Objectif : détecter la voix synthétique (audio seul ; la vidéo viendra plus tard), sans toucher au pipeline image.
- Données : `LA.zip` d'Edinburgh DataShare (7,64 Go, MD5 `30c98f11d8b2bc21f2c257bfd78bb5c5`), extrait dans `data/raw/audio/` (non versionné).
- Décisions :
  - Partitions **officielles** train / dev / eval conservées ; dev joue le rôle de validation.
  - Labels identiques à l'image : 0 = REAL (bonafide), 1 = FAKE (spoof). Manifests `data/processed/audio/*.csv` versionnés (`.gitignore` adapté).
  - Lecture audio avec `soundfile` (indépendant du backend torchaudio) ; log-mel calculé **dans le modèle** (`torchaudio`), donc sur GPU sur Colab.
  - Durée fixe 4 s : répétition si trop court ; fenêtre aléatoire en train, début du fichier en dev/eval (déterministe).
  - Log-mel : n_fft 512, fenêtre 25 ms, pas 10 ms, 80 bandes, 20–8000 Hz -> entrée (1, 80, 401).
  - `AudioCNN` : 4 blocs Conv-BN-ReLU-MaxPool (16/32/64/128), pooling adaptatif, dropout 0.3, ~98k paramètres.
  - Déséquilibre (~9:1) : CrossEntropy pondérée, w_c = n / (2·n_c), calculés sur train (≈ 4.9 REAL, 0.56 FAKE).
  - Sélection du modèle et early stopping sur l'**EER dev** (l'accuracy est trompeuse à 9:1).
  - Seuil : point EER de **dev**, enregistré dans `threshold_dev.json`, réutilisé tel quel sur eval. Jamais réglé sur eval.
  - Sorties dans des sous-dossiers `audio/` et noms distincts (`metrics_audio_*.json`, `predictions_audio_*.csv`) : rien n'écrase la partie image.
- Points d'attention :
  - eval contient des attaques absentes de train (A07–A19) : un EER plus élevé que sur dev est attendu.
  - Biais connu d'ASVspoof 2019 LA : la durée du silence en début/fin de fichier est corrélée au label (Müller et al., 2021). La baseline peut en partie l'exploiter ; piste : supprimer les silences et comparer.
  - Environnement local : Python 3.14, torch 2.14 CPU ; torchaudio 2.11 (CPU) suffit pour le log-mel.
- Manifests générés à partir des protocoles officiels : train 25 380 (2 580 REAL / 22 800 FAKE), dev 24 844 (2 548 / 22 296), eval 71 237 (7 355 / 63 882). Fins de ligne LF forcées (CSV identiques sous Windows et Colab).
- Smoke test CPU sur 256 vrais fichiers (protocoles + extraits lus dans LA.zip distant) : entraînement ~10 s, évaluation dev puis eval ~7 s chacune ; `--split eval` refuse de tourner sans seuil dev. Durées observées 0,7 à 8,5 s, 16 kHz mono.
- Bug corrigé pendant le smoke test : quand le sous-ensemble couvrait toute la partition dans un autre ordre, labels et filepaths étaient désalignés dans `predictions_audio_*.csv` ; `evaluate_audio.py` passe désormais toujours par la liste d'indices.
- Prochaines étapes : extraction complète de LA.zip, smoke test local sur les vraies données, entraînement complet sur Colab (`notebooks/04_train_audio_colab.ipynb`).

## Session 6 — Extension vidéo (FaceForensics++ c23)
- Dataset choisi : **FaceForensics++ c23** (plutôt que Celeb-DF v2) : partitions officielles par identité
  (720 / 140 / 140) et 4 méthodes de manipulation permettant une analyse par méthode. Celeb-DF pourra servir
  plus tard de test inter-datasets. Accès sur formulaire, demandé par l'équipe.
- Décisions :
  - Manifests vidéo `data/processed/video/videos_*.csv` générés depuis `splits/{train,val,test}.json` officiels :
    train 3 600 (720 REAL / 2 880 FAKE), val 700 (140 / 560), test 700 (140 / 560). Contrôle : aucune identité commune.
  - Extraction des visages une seule fois (`video_faces.py`) : 16 images uniformément réparties, YuNet (OpenCV,
    léger, CPU), visage le plus confiant, carré + 30 % de marge, 224x224 JPEG. Repli : recadrage central si
    aucun visage (colonne `face_found` pour le mesurer). Reprise possible (fichier `_done.json` par vidéo).
  - Manifests par image (`frames_*.csv`) dans `data/interim/video/` (non versionnés : ils dépendent de l'extraction).
  - Modèle : EfficientNet-B0 ImageNet (torchvision), nouvelle tête 2 classes, dropout 0.3, AdamW lr 3e-4,
    CrossEntropy pondérée (≈ 2.5 REAL / 0.625 FAKE), précision mixte sur GPU.
  - Score vidéo = moyenne des prob_fake des images ; sélection du modèle sur l'**AUC vidéo de val**.
  - Seuil : point EER de val (`threshold_val.json`), réutilisé tel quel sur test.
  - Normalisation et augmentation : `build_transforms` existant (statistiques ImageNet, flip horizontal en train).
- Smoke test CPU sur 60 vidéos synthétiques au format FF++ (photo de visage du domaine public, visage
  « manipulé » par flou + teinte) : détection du visage 100 %, entraînement 1 epoch ~30 s, val puis test OK,
  alignement labels / chemins vérifié. `evaluate_video.py --split test` refuse de tourner sans seuil val.
- Environnement local : torchvision 0.29 (CPU) et opencv-python 5.1 installés pour le test.
- Prochaines étapes : accès FF++, téléchargement c23 et entraînement complet sur Colab (`notebooks/05_train_video_colab.ipynb`).
- Colab audio : le notebook 03 télécharge désormais `LA.zip` directement depuis Edinburgh DataShare (reprise
  automatique, vérification MD5 avec `hashlib`), puis le copie sur Drive seulement s'il est intact ; les sessions
  suivantes le réutilisent. Évite de téléverser 7,6 Go depuis une connexion lente.
- Notebooks 03 et 04 : la première cellule s'arrête avec un message clair s'ils sont exécutés hors de Colab
  (`google.colab` absent en local).
- Intégration au dépôt : travail audio/vidéo porté sur la branche `feature/audio-video` à partir du `main` à jour (résultats ViT conservés). Notebooks renumérotés `04_train_audio_colab.ipynb` et `05_train_video_colab.ipynb` (le 03 est le notebook ViT).
