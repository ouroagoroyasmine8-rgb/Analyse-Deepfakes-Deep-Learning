# Rapport de comparaison — CNN vs Vision Transformer (CIFAKE)

> Détection d'images réelles vs générées (deepfakes) sur le dataset **CIFAKE**.
> Évaluation sur **20 000 images de test jamais vues**, même seuil (0,5), mêmes métriques.

---

## 1. Résumé exécutif

Deux approches de deep learning ont été entraînées et comparées sur la détection d'images
générées par IA : un **CNN simple** entraîné depuis zéro et un **Vision Transformer (ViT-Small/16)**
pré-entraîné par transfert learning.

- Le **ViT obtient les meilleurs résultats** sur toutes les métriques : **accuracy 99,22 %**
  contre **96,09 %** pour le CNN (**+3,13 points**), avec **5 fois moins d'erreurs**
  (157 vs 783 sur 20 000 images).
- Le **CNN reste un excellent baseline léger** : 96 % d'accuracy avec seulement **0,62 M de
  paramètres** (35 fois moins que le ViT) et un entraînement sans pré-entraînement.
- Le gain du ViT s'explique surtout par le **transfert learning** (pré-entraînement ImageNet-21k)
  et une représentation globale par patches, au prix d'un **coût de calcul bien plus élevé**.

**Recommandation** : ViT pour la performance maximale, CNN pour les environnements contraints
(embarqué, temps réel, peu de données/GPU).

---

## 2. Contexte et objectif

La prolifération des images et vidéos générées par IA (deepfakes) rend nécessaire la mise au
point de détecteurs automatiques fiables, capables de repérer des artefacts visuels souvent
invisibles à l'œil nu (textures, motifs répétitifs, incohérences de couleur/lumière, artefacts
haute fréquence).

L'objectif de ce travail est de **comparer deux familles d'architectures** sur une tâche de
classification binaire (REAL vs FAKE) :

1. **CNN** — réseau convolutif, adapté à la détection de motifs locaux.
2. **Vision Transformer** — attention globale sur des patches, avec transfert learning.

---

## 3. Dataset — CIFAKE

| Élément | Détail |
|---|---|
| Classe REAL | Images réelles issues de CIFAR-10 |
| Classe FAKE | Images générées par IA (Stable Diffusion) |
| Résolution | 32 × 32 pixels, RGB, JPEG |
| Train (fourni) | 50 000 REAL + 50 000 FAKE |
| Test (fourni) | 10 000 REAL + 10 000 FAKE |

**Découpage utilisé (reproductible, seed 42, stratifié) :**

| Split | Taille | Composition |
|---|---|---|
| Train | 90 000 | 45 000 REAL / 45 000 FAKE |
| Validation | 10 000 | 5 000 / 5 000 (extrait du train) |
| Test | 20 000 | 10 000 / 10 000 (test Kaggle intact, jamais vu) |

Aucune fuite entre splits, classes équilibrées. Les images ne sont pas versionnées (voir `.gitignore`),
seuls les CSV de splits le sont.

---

## 4. Les deux modèles

### 4.1 CNN — `SimpleCNN` (from scratch)

- 3 blocs **Conv2d(3×3) + ReLU + MaxPool2d** (canaux 32 → 64 → 128).
- Aplatissement puis **dense 2048 → 256**, ReLU, **Dropout 0.5**, sortie 2 classes.
- **618 306 paramètres**, entraîné **depuis zéro** (poids aléatoires).
- Entrée 32 × 32, normalisation [-1, 1].

### 4.2 Vision Transformer — `vit_small_patch16_224.augreg_in21k_ft_in1k`

- ViT-Small, patchs 16 × 16, **196 patches** (image 14 × 14 patches).
- **21,7 M paramètres**, **pré-entraîné** sur ImageNet-21k puis fine-tuné sur ImageNet-1k.
- Images 32 × 32 **agrandies à 224 × 224** (taille attendue par le ViT), normalisation ImageNet.
- Fine-tuning complet sur CIFAKE avec 2 classes de sortie.

### 4.3 Comparaison des architectures

| Critère | CNN | ViT-Small/16 |
|---|---|---|
| Paramètres | **0,62 M** | 21,7 M |
| Pré-entraînement | Non (from scratch) | **Oui (ImageNet-21k)** |
| Résolution d'entrée | 32 × 32 | 224 × 224 (upscale) |
| Mécanisme | Convolutions locales | Self-attention globale (patches) |
| Coût d'entraînement | Faible | **Élevé** (GPU requis) |
| Coût d'inférence | **Faible** | Plus élevé |

---

## 5. Protocole expérimental (équité)

- Les deux modèles sont évalués sur **le même `test.csv`** (20 000 images jamais vues).
- **Même seuil de décision (0,5)** et **mêmes métriques** (accuracy, precision, recall, F1, ROC-AUC).
- **Aucun réglage sur le test** — le test n'a servi qu'à mesurer les performances finales.
- La comparaison est automatisée par `src/utils/compare_models.py`, qui vérifie que les deux
  modèles ont prédit exactement les mêmes fichiers, superpose les courbes ROC et produit un
  tableau comparatif.

**Hyperparamètres d'entraînement :**

| | CNN | ViT |
|---|---|---|
| Optimiseur | Adam | AdamW |
| Learning rate | 1e-3 | 1e-4 |
| Batch size | 128 | 128 |
| Époques | jusqu'à 20 (early stopping) | 5 |
| Scheduler | — | Warmup 300 + cosinus |
| Précision mixte (AMP) | — | Oui |
| Augmentation (train) | Flip horizontal | Flip horizontal |

---

## 6. Résultats sur le test (20 000 images)

| Métrique | CNN | ViT | Écart |
|---|---|---|---|
| **Accuracy** | 0,96085 | **0,99215** | +0,0313 |
| **Precision (FAKE)** | 0,9581 | **0,9910** | +0,0329 |
| **Recall (FAKE)** | 0,9638 | **0,9933** | +0,0295 |
| **F1 (FAKE)** | 0,9610 | **0,9922** | +0,0312 |
| **ROC-AUC** | 0,9926 | **0,9997** | +0,0071 |

### Matrices de confusion

**CNN**
```
                Prédit REAL   Prédit FAKE
Réel REAL           9579           421
Réel FAKE            362          9638
```

**ViT**
```
                Prédit REAL   Prédit FAKE
Réel REAL           9910            90
Réel FAKE             67          9933
```

| Erreurs | CNN | ViT |
|---|---|---|
| Faux positifs (REAL → FAKE) | 421 | **90** |
| Faux négatifs (FAKE → REAL) | 362 | **67** |
| **Total erreurs** | 783 | **157** |

Figures : `results/vit/roc_cnn_vs_vit.png` (courbes ROC), `results/vit/confusion_matrix_vit.png`,
`outputs/figures/confusion_matrix.png` (CNN), `results/vit/courbes_vit.png` (courbes d'apprentissage).

---

## 7. Analyse et interprétation

1. **Le ViT domine sur toutes les métriques.** Gain de +3,1 points d'accuracy et de F1, et
   ROC-AUC quasi parfaite (0,9997). Il divise le nombre total d'erreurs par ~5 (783 → 157),
   avec une forte baisse des faux positifs (421 → 90) : il confond beaucoup moins les vraies
   images avec des fausses.

2. **Le transfert learning est un facteur clé.** Le ViT démarre avec des représentations déjà
   riches (ImageNet-21k), ce qui lui permet d'atteindre 98–99 % dès l'époque 1. Le CNN apprend
   tout depuis zéro, uniquement à partir de 90 000 images 32 × 32.

3. **Le CNN généralise très bien pour sa taille.** Validation 0,9597 / Test 0,9608 : quasi
   identiques, donc pas d'overfitting notable. C'est un **baseline solide et léger**.

4. **Légère tendance à l'overfitting côté ViT.** À l'époque 5 : train 0,9999 vs validation
   0,992 ; l'écart reste faible, mais un réglage (fine-tuning partiel, plus d'augmentation,
   régularisation) pourrait encore stabiliser.

5. **Le coût n'est pas comparable.** Le ViT a ~35 fois plus de paramètres, travaille en
   224 × 224 (≈49 fois plus de pixels) et nécessite un GPU. Le CNN s'entraîne et s'infère
   beaucoup plus vite et tient dans des environnements contraints.

### Compromis performance / coût

| Besoin | Modèle recommandé |
|---|---|
| Performance maximale, GPU disponible | **ViT** |
| Embarqué / temps réel / CPU / peu de ressources | **CNN** |
| Peu de données étiquetées | **ViT** (transfert learning) |
| Interprétabilité des motifs locaux | **CNN** |

---

## 8. Limites

- **CIFAKE est un dataset simplifié** (32 × 32, généré par Stable Diffusion). Les résultats ne
  se transfèrent pas directement aux deepfakes réalistes (visages, vidéos : Celeb-DF,
  FaceForensics++), où les artefacts sont différents.
- **Basses résolutions** : le ViT doit agrandir 32 → 224, ce qui introduit une interpolation et
  un coût inutile ; un ViT à patchs plus petits ou une résolution native serait plus adapté.
- **Une seule graine / un seul run** : pas d'intervalle de confiance ; idéalement répéter avec
  plusieurs seeds.
- **Pas de calibration des probabilités** ni d'analyse des faux positifs par type d'image.

---

## 9. Conclusion et recommandations

Les deux modèles détectent efficacement les images générées sur CIFAKE. Le **ViT-Small/16
pré-entraîné est le meilleur modèle** (99,22 % d'accuracy, 0,9997 ROC-AUC) et l'approche à
privilégier lorsque la performance prime. Le **CNN** reste une solution **légère et compétente**
(96 %), pertinente pour les contextes à ressources limitées.

**Pistes d'amélioration :**
1. Répéter les expériences avec plusieurs seeds et reporting d'intervalle de confiance.
2. Tester des variantes de ViT adaptées au 32 × 32 (patchs 4/8) et du fine-tuning partiel.
3. Ajouter de l'augmentation (rotation, color jitter, mixup) pour réduire l'overfitting.
4. Valider sur un dataset plus réaliste (Celeb-DF / FaceForensics++) pour tester la généralisation.
5. Calibrer les probabilités (temperature scaling) et analyser les erreurs.

---

## 10. Reproduction et fichiers

**Code**
- `src/models/cnn.py` — architecture CNN.
- `src/training/train.py` — boucle d'entraînement CNN.
- `src/training/evaluate.py` — métriques, matrice de confusion, prédictions par image.
- `src/utils/compare_models.py` — comparaison CNN vs ViT, courbes ROC.
- `notebooks/02_train_colab.ipynb` — entraînement CNN sur Colab GPU.
- `notebooks/03_vit_finetune_colab.ipynb` — fine-tuning ViT sur Colab GPU.

**Résultats (versionnés)**
- `results/vit/metrics_vit.json`, `results/vit/history_vit.csv`
- `results/vit/comparison_cnn_vs_vit.{csv,json}`
- `results/vit/predictions_test_vit.csv`
- `results/vit/roc_cnn_vs_vit.png`, `results/vit/confusion_matrix_vit.png`, `results/vit/attention_vit.png`

**Reproduire la comparaison**
```bash
python src/utils/compare_models.py \
  --cnn path/to/predictions_test.csv \
  --vit results/vit/predictions_test_vit.csv
```
