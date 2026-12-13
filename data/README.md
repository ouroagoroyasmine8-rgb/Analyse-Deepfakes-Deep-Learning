# Données — CIFAKE

Ce dossier ne contient **que les manifests de split** (versionnés). Les images brutes
restent dans `data/raw/` (non versionné, voir `.gitignore`).

## 1. Récupérer le dataset
Télécharger **CIFAKE** depuis Kaggle, puis placer le contenu extrait ainsi :

```
data/raw/
├─ train/
│  ├─ REAL/   (50 000 images .jpg)
│  └─ FAKE/   (50 000 images .jpg)
└─ test/
   ├─ REAL/   (10 000 images .jpg)
   └─ FAKE/   (10 000 images .jpg)
```

Images : RGB 32x32 JPEG.

Référence archive (archive(1).zip) :
- SHA256 : `1839206C1462371F5C885EDA1660B448EA7ABF52EE81FCC71E5E4651A4A11389`

## 2. Générer les splits (identique pour tout le monde)
Depuis la racine du projet :

```bash
python src/data/splits.py
```

Cela produit :
- `data/processed/train.csv` (90 000)
- `data/processed/val.csv`   (10 000, extrait du train Kaggle)
- `data/processed/test.csv`  (20 000, test Kaggle intact)

Les CSV contiennent `filepath` (relatif à `data/raw/`) et `label` (0=REAL, 1=FAKE).
Ils sont **versionnés** : c'est ce qui garantit un split identique pour comparer CNN et ViT.

---

# Données audio — ASVspoof 2019 LA

Seuls les manifests `data/processed/audio/{train,dev,eval}.csv` sont versionnés. L'audio brut reste
dans `data/raw/audio/` (non versionné).

## 1. Récupérer le dataset
Télécharger **`LA.zip`** depuis Edinburgh DataShare : https://datashare.ed.ac.uk/handle/10283/3336
(7 640 952 520 octets, licence ODC-By 1.0).

- MD5 publié : `30c98f11d8b2bc21f2c257bfd78bb5c5`

Le dézipper dans `data/raw/audio/` :

```
data/raw/audio/
└─ LA/
   ├─ ASVspoof2019_LA_cm_protocols/   (protocoles : fichier -> bonafide/spoof, attaque)
   ├─ ASVspoof2019_LA_train/flac/     (25 380 .flac)
   ├─ ASVspoof2019_LA_dev/flac/       (24 844 .flac)
   └─ ASVspoof2019_LA_eval/flac/      (71 237 .flac)
```

## 2. Générer les manifests
```bash
python src/data/audio_splits.py
```

Colonnes : `filepath` (relatif à `data/raw/audio/`), `label` (0 = REAL/bonafide, 1 = FAKE/spoof),
`speaker`, `attack_id` (`bonafide`, A01–A06 en train/dev, A07–A19 en eval).
Les partitions officielles ne sont **ni mélangées entre elles ni redécoupées** ; seul l'ordre des
lignes est mélangé (seed 42) pour que les sous-ensembles de test rapides contiennent les deux classes.

---

# Données vidéo — FaceForensics++ (c23)

Seuls les manifests `data/processed/video/videos_{train,val,test}.csv` sont versionnés. Les vidéos
(`data/raw/video/`) et les visages extraits (`data/interim/video/`) ne le sont pas.

## 1. Obtenir l'accès et télécharger
1. Remplir le formulaire d'accès indiqué sur https://github.com/ondyari/FaceForensics : on reçoit le
   script `download-FaceForensics.py` (chaque utilisateur accepte lui-même les conditions d'utilisation).
2. Télécharger les vidéos c23 (originales + 4 méthodes) :

```bash
python download-FaceForensics.py data/raw/video -d original       -c c23 -t videos
python download-FaceForensics.py data/raw/video -d Deepfakes      -c c23 -t videos
python download-FaceForensics.py data/raw/video -d Face2Face      -c c23 -t videos
python download-FaceForensics.py data/raw/video -d FaceSwap       -c c23 -t videos
python download-FaceForensics.py data/raw/video -d NeuralTextures -c c23 -t videos
```

Pour un simple test local, l'option `-n` (nombre de vidéos) du script permet de n'en télécharger que quelques-unes.

Structure attendue :
```
data/raw/video/
├─ original_sequences/youtube/c23/videos/000.mp4 ... 999.mp4
└─ manipulated_sequences/<Méthode>/c23/videos/000_003.mp4 ...
```

## 2. Manifests et visages
```bash
python src/data/video_splits.py      # télécharge les partitions officielles (splits/*.json) si besoin
python src/data/video_faces.py       # 16 visages par vidéo -> data/interim/video/
```

Colonnes des manifests vidéo : `filepath` (relatif à `data/raw/video/`), `label` (0 = REAL, 1 = FAKE),
`method` (`original`, `Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`), `video_id`.
Les partitions officielles regroupent les vidéos par identité : aucune personne n'apparaît dans deux partitions.
