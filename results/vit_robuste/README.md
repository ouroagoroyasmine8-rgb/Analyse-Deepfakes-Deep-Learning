
# ViT robuste aux dégradations

Résultats du notebook `notebooks/07_vit_robuste_colab.ipynb`.

Le ViT-Small/16 de `best_vit.pth` (Release v1.0) est entraîné 3 époques de plus (AdamW, lr 3e-5),
une image d'entraînement sur deux étant dégradée au hasard (JPEG, flou, bruit ou réduction, niveau tiré
dans un intervalle continu). Le modèle retenu maximise la moyenne des précisions sur la validation propre
et sur une validation dégradée. Il est ensuite évalué avec le protocole de `docs/robustness_protocol.md`
(17 conditions, graine 42), comme le ViT d'origine.

## Résultats sur le test (20 000 images)

| | ViT d'origine | ViT robuste |
|---|---|---|
| Test propre | 0,9922 | 0,9908 |
| Moyenne sous dégradation | 0,8165 | 0,9733 |
| JPEG | 0,957 | 0,976 |
| Flou | 0,702 | 0,972 |
| Bruit | 0,865 | 0,976 |
| Réduction | 0,672 | 0,968 |
| Pire cas | 0,589 (flou 1) | 0,931 (JPEG 10) |

Au niveau le plus fort de réduction (×0,25), le rappel FAKE passe de 0,24 à 0,92.

## Limites

- Les familles de dégradations utilisées à l'entraînement sont celles du test : le gain porte sur des
  dégradations connues. La généralisation à une dégradation absente de l'entraînement n'a pas été mesurée
  (paramètre `EXCLURE` du notebook).
- Sur le test propre, 137 images REAL sont classées FAKE (environ 90 avec le ViT d'origine).

## Fichiers

- `history_vit_robuste.csv`, `courbes_vit_robuste.png` : validation propre et dégradée par époque (0 = modèle de départ)
- `metrics_vit_robuste.json` : métriques sur le test propre et paramètres d'entraînement
- `robustness_vit_robuste.csv` : une ligne par condition du protocole
- `robustness_vit_avant_apres.csv`, `robustness_resume_vit_robuste.csv` : comparaison avec le ViT d'origine
- `robustness_accuracy_avant_apres.png`, `robustness_auc_avant_apres.png` : courbes avant / après

Poids : `best_vit_robuste.pth`, dans la Release v1.0.
