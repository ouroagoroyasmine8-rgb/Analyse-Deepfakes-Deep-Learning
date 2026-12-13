# Protocole de robustesse commun (CNN et ViT)

But : mesurer comment la détection REAL / FAKE résiste à des images abîmées, avec **exactement le même test** pour les deux modèles.

## Règles
- Même `data/processed/test.csv` (20 000 images), modèles déjà entraînés, **aucun réentraînement**.
- La perturbation est appliquée à l'image **32×32 avant le modèle** (le ViT fait ensuite son propre agrandissement en 224×224).
- Même graine (42) : le bruit ajouté à une image donnée est identique pour les deux modèles.
- Seuil de décision 0,5, mêmes métriques : accuracy, F1 (FAKE), rappel REAL, rappel FAKE, ROC-AUC.
- Code unique : `src/utils/robustness.py` (ne pas changer `PERTURBATIONS` sans prévenir l'autre).

## Perturbations et niveaux

| Perturbation | Niveaux | Imite |
|---|---|---|
| `jpeg` | qualité 90, 70, 50, 30, 10 | recompression (réseaux sociaux) |
| `flou` | sigma 0,5 ; 1 ; 1,5 ; 2 px | flou de mise au point |
| `bruit` | écart-type 0,02 ; 0,05 ; 0,10 ; 0,20 (pixels dans [0, 1]) | bruit de capteur |
| `reduction` | ×0,75 ; ×0,5 ; ×0,25 puis retour en 32×32 (bicubique) | miniature agrandie |

Soit 17 conditions : 1 propre + 16 abîmées.

## Lancer
Notebook `notebooks/06_robustness_colab.ipynb`. Pour le CNN : placer `best_model.pth` dans `MyDrive/cifake_runs_vit/checkpoints/best_model_cnn.pth` (ou changer `CNN_CKPT`).

## Sorties (`results/robustesse/`)
- `robustness_vit.csv`, `robustness_cnn.csv`, `robustness_all.csv` : une ligne par (modèle, perturbation, niveau)
- `robustness_resume.csv` : précision propre, moyenne sous perturbation, par type, pire cas
- `robustness_accuracy.png`, `robustness_auc.png` : courbes selon le niveau
- `perturbations_exemples.png` : exemples d'images abîmées
