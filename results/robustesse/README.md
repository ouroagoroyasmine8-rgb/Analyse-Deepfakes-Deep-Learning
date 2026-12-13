# Robustesse

Résultats obtenus avec `notebooks/06_robustness_colab.ipynb` (protocole : `docs/robustness_protocol.md`).
Les 20 000 images du test sont dégradées selon 16 conditions avant d'être passées au modèle (graine 42, seuil 0,5).

## Fichiers

- `robustness_vit.csv` : une ligne par condition (accuracy, F1, rappel REAL et FAKE, ROC-AUC, probabilité FAKE moyenne).
- `robustness_all.csv` : ensemble des conditions pour les modèles évalués.
- `robustness_resume.csv` : précision propre, précision moyenne sous perturbation, moyenne par type, pire cas.
- `robustness_accuracy.png`, `robustness_auc.png` : évolution des métriques selon le niveau de dégradation.
- `perturbations_exemples.png` : exemples d'images dégradées.

## ViT-Small/16

| Perturbation | Niveaux | Accuracy |
|---|---|---|
| aucune | – | 0,9922 |
| JPEG | qualité 90 / 70 / 50 / 30 / 10 | 0,992 / 0,991 / 0,984 / 0,956 / 0,860 |
| flou | sigma 0,5 / 1 / 1,5 / 2 | 0,939 / 0,589 / 0,614 / 0,665 |
| bruit | écart-type 0,02 / 0,05 / 0,10 / 0,20 | 0,986 / 0,965 / 0,869 / 0,638 |
| réduction | ×0,75 / ×0,5 / ×0,25 | 0,811 / 0,591 / 0,613 |

Précision moyenne sous perturbation : 0,817 (JPEG 0,957, bruit 0,865, flou 0,702, réduction 0,672).
Pire cas : flou de sigma 1 (0,589).

Le modèle reste fiable face à la compression JPEG et à un bruit faible. En revanche, le flou et la réduction
de taille font fortement chuter la précision. Les erreurs concernent presque uniquement des images FAKE
classées REAL : le rappel REAL reste supérieur à 0,93 (sauf pour le bruit le plus fort), alors que le rappel
FAKE descend jusqu'à 0,18. Le modèle semble donc s'appuyer sur les détails fins des images générées,
que ces deux perturbations effacent.

Les résultats du CNN seront ajoutés lorsque ses poids seront disponibles.
