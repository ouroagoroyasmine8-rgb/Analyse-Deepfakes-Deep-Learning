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
