# Résultats du ViT-Small/16 (test CIFAKE, 20 000 images)

Produits par `notebooks/03_vit_finetune_colab.ipynb` (timm `vit_small_patch16_224.augreg_in21k_ft_in1k`, 5 époques, AdamW 1e-4, seed 42). Poids : `best_vit.pth` dans la Release v1.0.

| Fichier | Contenu |
|---|---|
| `metrics_vit.json` | accuracy, précision / rappel / F1 (FAKE), ROC-AUC, matrice de confusion |
| `history_vit.csv` | loss et accuracy train / val par époque |
| `predictions_test_vit.csv` | une ligne par image : `filepath`, `label`, `prob_fake`, `pred` |
| `comparison_cnn_vs_vit.csv` / `.json` | métriques CNN vs ViT sur les mêmes 20 000 images (`src/utils/compare_models.py`) |
| `courbes_vit.png` | courbes d'apprentissage |
| `confusion_matrix_vit.png` | matrice de confusion du test |
| `roc_cnn_vs_vit.png` | courbes ROC des deux modèles |
| `attention_vit.png` | cartes d'attention (attention rollout) |

Résumé : accuracy 0,9922, F1 0,9922, ROC-AUC 0,9997 (157 erreurs sur 20 000).
