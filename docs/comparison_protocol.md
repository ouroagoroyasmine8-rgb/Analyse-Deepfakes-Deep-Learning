# Protocole de comparaison CNN vs ViT

## Règle d'or (équité)
- Les deux modèles sont évalués sur **le même `data/processed/test.csv`** (20 000 images jamais vues à l'entraînement).
- **Même seuil de décision (0.5)** et **mêmes métriques**.
- On ne règle **rien** sur le test (pas de réglage d'hyperparamètres dessus).

## Format obligatoire du fichier de prédictions
Chaque modèle doit produire un CSV avec **au minimum** ces colonnes :
- `filepath` : chemin relatif, identique à celui du `test.csv`
- `label` : vrai label (0 = REAL, 1 = FAKE)
- `prob_fake` : probabilité prédite que l'image soit FAKE (après softmax, dans [0, 1])

`src/training/evaluate.py` produit déjà ce format (`predictions_test.csv`).

## Côté ViT (binôme)
1. Charger le **même `test.csv`** avec les transforms adaptés (ex. resize 224 + stats ImageNet).
2. Calculer `prob_fake` pour chaque image.
3. Sauvegarder `predictions_test_vit.csv` avec les colonnes ci-dessus.

## Lancer la comparaison
```bash
python src/utils/compare_models.py \
  --cnn path/to/predictions_test.csv \
  --vit path/to/predictions_test_vit.csv
```

Le script :
- vérifie que les deux modèles ont évalué **les mêmes fichiers** (sinon avertit),
- affiche un tableau comparatif (accuracy, precision, recall, F1, ROC-AUC),
- trace les **courbes ROC superposées**,
- sauvegarde `comparison_cnn_vs_vit.csv/.json` et `roc_cnn_vs_vit.png`.

## Partie audio (ASVspoof 2019 LA)
Mêmes principes, avec deux différences liées au déséquilibre des classes (~9 FAKE pour 1 REAL) :
- **Métrique principale : EER** (Equal Error Rate), indépendante de tout seuil, calculée sur eval.
- **Seuil de décision = seuil EER choisi sur dev** (pas 0.5), réutilisé tel quel sur eval pour le F1 et
  la matrice de confusion. `evaluate_audio.py --split eval` refuse de tourner sans `threshold_dev.json`.

Fichier de prédictions : `predictions_audio_<split>.csv` avec au minimum `filepath,label,prob_fake`
(+ `pred`, `attack_id`). Tout autre modèle audio doit produire ce format sur le même
`data/processed/audio/eval.csv` et rapporter aussi l'EER par attaque (`per_attack_eer_eval.csv`).

## Partie vidéo (FaceForensics++ c23)
- Évaluation **au niveau vidéo** sur `data/processed/video/videos_test.csv` (700 vidéos) : score vidéo =
  moyenne des `prob_fake` de ses images. Les métriques par image sont indicatives seulement.
- Métriques : ROC-AUC (principale, usuelle sur FF++), EER, F1 et matrice de confusion au **seuil choisi sur val**
  (`threshold_val.json`), plus AUC/EER par méthode de manipulation.
- Fichier de prédictions : `predictions_video_test.csv` avec au minimum `filepath,label,prob_fake`, où
  `filepath` est le chemin de la vidéo (identique au manifest).
