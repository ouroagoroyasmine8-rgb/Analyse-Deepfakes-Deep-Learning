# Brief : détection de deepfakes audio

## Objectif
Ajouter au projet une détection voix réelle / voix synthétique, sans casser la partie image (CNN sur CIFAKE).

## Avant de coder
Lire `README.md`, `docs/journal.md`, `docs/comparison_protocol.md` et `src/`. Proposer un plan et attendre ma validation.

## Données : ASVspoof 2019, partie LA
- Source : https://datashare.ed.ac.uk/handle/10283/3336 (fichier `LA.zip`, plusieurs Go, licence ODC-By 1.0).
- Placer dans `data/raw/audio/` (ne jamais commiter). Je lance le téléchargement moi-même.
- Garder les partitions officielles train / dev / eval. Ne pas les mélanger ni les redécouper.
- eval contient des attaques absentes de train : un score plus faible que sur dev est attendu.
- Classes très déséquilibrées (environ 9 spoof pour 1 bonafide en train) : pondérer la loss.

## Conventions (identiques à la partie image)
- Labels : 0 = REAL (bonafide), 1 = FAKE (spoof).
- Manifests CSV `filepath,label` dans `data/processed/audio/`.
- Prédictions : CSV `filepath,label,prob_fake`.
- Seed et hyperparamètres dans `configs/audio.yaml`.

## Baseline
1. Audio mono 16 kHz, durée fixe de 4 s (couper ou répéter).
2. Spectrogramme log-mel avec torchaudio.
3. Petit CNN avec pooling adaptatif (accepte toute taille d'entrée).
4. Métriques : EER (principale), ROC-AUC, F1, matrice de confusion. Choisir le seuil sur dev, jamais sur eval.

## Fichiers attendus
`src/data/audio_splits.py`, `src/data/audio_dataset.py`, `src/models/audio_cnn.py`,
`src/training/train_audio.py`, `src/training/evaluate_audio.py`, `notebooks/04_train_audio_colab.ipynb`.

## Contraintes
- Pas de GPU en local : test rapide sur CPU (mode `--smoke`), entraînement complet sur Colab.
- Ajouter `torchaudio` et `soundfile` à `requirements.txt`.
- Noter les décisions dans `docs/journal.md`.
