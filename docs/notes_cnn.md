# Notes — Bases des CNN

## Une image = une grille de nombres
Une image RGB 32x32 est une grille de 32x32 cases, chacune avec 3 valeurs (Rouge, Vert, Bleu).
Le CNN ne voit pas une image, il voit des nombres.

## Convolution
Un **filtre (kernel)** = petite grille de poids (ex. 3x3). Il **glisse** sur l'image et, à chaque
position, calcule un **score** : « ce petit motif est-il présent ici ? ».
L'ensemble des scores = **feature map** (carte d'activation).

- **Stride** : taille du pas du filtre (1 = avance d'une case).
- **Padding** : bord ajouté pour ne pas perdre les bords de l'image.
- En empilant les couches, on détecte des motifs de plus en plus complexes :
  contours/edges -> textures -> formes -> concepts.

## Pooling
Le **max pooling** garde la valeur la plus forte dans une zone : l'image rétrécit, on garde
l'essentiel, et le modèle devient moins sensible aux petits décalages (translation).

## Fully connected
On aplatit les feature maps et on combine pour produire la décision finale : **REAL** ou **FAKE**.

## Entraînement
1. Filtres initialisés aléatoirement -> prédictions mauvaises.
2. La **loss** mesure l'erreur.
3. La **backpropagation** calcule comment corriger chaque poids.
4. L'**optimiseur** applique la correction.
Répété sur beaucoup d'images -> les filtres apprennent les indices utiles.

## Overfitting (surapprentissage)
Mémoriser au lieu de comprendre : l'erreur **train** baisse mais l'erreur **validation** remonte.
Remèdes : plus de données, augmentation, dropout, early stopping, régularisation.

## Indices de deepfake (CIFAKE)
Textures trop lisses/artificielles, motifs répétitifs, incohérences de couleur/lumière,
artefacts haute fréquence. La convolution est bien adaptée pour capter ces micro-défauts.
