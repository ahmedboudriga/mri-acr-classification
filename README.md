# Classification d'IRM mammaires — ACR2 à ACR5

Projet académique de deep learning appliqué à la classification de densité mammaire
selon l'échelle ACR (2 à 5) sur des images IRM en niveaux de gris.

> **Avertissement** : projet à visée pédagogique, non destiné au diagnostic médical.
> Les images ne sont pas publiées.

---

## Structure du dépôt

```
breast-mri-acr/
├── app.py                        # Application de démonstration (Gradio)
├── requirements.txt
├── notebooks/                    # Un notebook par étape (Google Colab)
│   ├── 01_eda.ipynb              # Exploration des données
│   ├── 02_preprocessing.ipynb   # Prétraitement et split
│   ├── 03_cnn_scratch.ipynb     # Approche 1 : CNN from scratch
│   ├── 04_transfer_learning.ipynb  # Approches 2 et 3 : ResNet18
│   └── 05_optimization.ipynb    # Ensemble et évaluation finale
├── src/
│   ├── data/
│   │   ├── preprocessing.py     # Transformations, Dataset, DataLoader
│   │   ├── patients.py          # Parsing des noms de fichiers
│   │   ├── split.py             # Découpage train/val/test par patiente
│   │   └── explore_dataset.py   # Statistiques EDA
│   ├── models/
│   │   ├── cnn.py               # SmallCNN (4 blocs conv)
│   │   └── transfer.py          # FrozenResNet18, FineTuneResNet18
│   ├── training/
│   │   └── train.py             # Entraînement (3 approches, validation croisée)
│   └── evaluation/
│       ├── test.py              # Évaluation ensemble sur le test (usage unique)
│       └── gradcam.py           # Génération des cartes Grad-CAM
├── runs/
│   └── cv/
│       ├── scratch_fold{0-3}/   # Checkpoints et historiques des 4 plis CNN
│       └── test_predictions_PRIVATE.csv
├── results/
│   ├── comparaison.md           # Tableau de comparaison des 3 approches
│   ├── test_cnn_ensemble.json   # Résultats test (évalué une seule fois)
│   └── gradcam/                 # Figures Grad-CAM (générées localement)
└── data/                        # Non versionné — données privées
    ├── dataset2/ACR{2-5}/       # 12 494 images JPG
    └── eda_local/               # CSV privés (split, prédictions)
```

---

## Données

Les données sont privées et ne sont pas publiées sur GitHub.  
Archive source : `projet_irm/projet_data.zip` (Google Drive privé).

- **12 494 images** JPG, niveaux de gris 8 bits, 311×227 px environ.
- **4 classes** : ACR2 (3 574), ACR3 (4 209), ACR4 (2 670), ACR5 (2 041).
- **36 numéros de patiente**, acquisitions W0–W7, côtés D et G.
- **Split par patiente** (aucune fuite) : train 7 405 / val 2 534 / test 2 555.

---

## Installation

```bash
git clone <url-du-depot>
cd breast-mri-acr
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Reproduire les expériences

> Les notebooks ont été exécutés sur Google Colab avec les données sur Drive.
> Les scripts `src/` peuvent être lancés localement si les données sont disponibles
> dans `data/`.

### 1. Préparer le split (si les données sont disponibles)

```bash
cd data
python ../src/data/patients.py          # génère eda_local/patients_PRIVATE.csv
python ../src/data/split.py             # génère eda_local/split_PRIVATE.csv
```

### 2. Entraîner un modèle

```bash
# Approche 1 — CNN scratch, pli 0
python src/training/train.py \
    --root . --out runs/cv/scratch_fold0 \
    --model scratch --fold 0

# Approche 2 — ResNet18 gelé, pli 0
python src/training/train.py \
    --root . --out runs/resnet_fold0 \
    --model resnet18 --fold 0

# Approche 3 — Fine-tuning layer4, pli 0
python src/training/train.py \
    --root . --out runs/ft_fold0 \
    --model resnet18_ft --fold 0 --lr 1e-3 --lr-backbone 1e-5
```

Options principales :

| Option | Défaut | Description |
|---|---|---|
| `--model` | `scratch` | `scratch`, `resnet18`, `resnet18_ft` |
| `--fold` | — | Pli de validation croisée (0–3) |
| `--epochs` | 30 | Nombre max d'époques |
| `--patience` | 7 | Arrêt anticipé sur macro-F1 val |
| `--batch-size` | 32 | Taille de lot |
| `--lr` | 1e-3 | Learning rate (tête) |
| `--lr-backbone` | 1e-5 | Learning rate backbone (fine-tuning) |
| `--seed` | 42 | Graine de reproductibilité |

### 3. Vérifier la cohérence des plis (sans toucher au test)

```bash
python src/evaluation/test.py --mode verif
```

### 4. Évaluer l'ensemble sur le test (usage unique — déjà fait)

```bash
# Ce script vérifie que results/test_cnn_ensemble.json n'existe pas avant d'écrire.
python src/evaluation/test.py --mode test
```

### 5. Générer les cartes Grad-CAM

```bash
python src/evaluation/gradcam.py --root .
# Sorties : results/gradcam/gradcam_grid.png
#           results/gradcam/gradcam_pred_vs_true.png
```

### 6. Lancer l'application

```bash
python app.py
# Ouvrir http://127.0.0.1:7860
```

---

## Résultats

### Validation croisée — 4 plis (test non évalué)

| Modèle | Macro-F1 image | Accuracy image |
|---|---|---|
| CNN scratch (ensemble) | **0,249 ± 0,029** | 0,352 |
| ResNet18 gelé | 0,233 ± 0,048 | 0,300 |
| ResNet18 fine-tuning | 0,226 ± 0,028 | 0,307 |

Critère de sélection : macro-F1 image moyen en validation croisée → **CNN scratch retenu**.

### Test — évaluation unique de l'ensemble CNN (4 plis)

| Métrique | Valeur |
|---|---|
| Accuracy image | 0,188 |
| Macro-F1 image | 0,182 |
| Macro-F1 examen | 0,146 (14 examens) |

> Baseline naïve (toujours prédire ACR3) : accuracy 0,339.  
> Les performances reflètent les limites structurelles du jeu de données :
> 36 patientes, étiquette d'examen appliquée à chaque coupe, fort déséquilibre.

---

## Architecture des modèles

### Approche 1 — CNN scratch (`SmallCNN`)

```
Conv(1→32) + BN + ReLU + MaxPool2d  →  112×112
Conv(32→64) + BN + ReLU + MaxPool2d →   56×56
Conv(64→128) + BN + ReLU + MaxPool2d→   28×28
Conv(128→256) + BN + ReLU + MaxPool2d→  14×14
AdaptiveAvgPool2d(1) → Flatten → Dropout(0.4) → Linear(256→4)
```

Paramètres : ~1,2 M. Entrée : 1×224×224 (niveaux de gris).

### Approche 2 — ResNet18 gelé

ResNet18 préentraîné ImageNet, backbone entièrement gelé, seule la couche `fc`
est entraînée. Entrée : 3×224×224 (canal gris dupliqué).

### Approche 3 — ResNet18 fine-tuning

Même base que l'approche 2, avec `layer4` dégelée (lr = 1e-5) et class weights
inversement proportionnels à la fréquence de classe.

---

## Prétraitement

1. Conversion en niveaux de gris.
2. Masquage du texte incrusté (bas de l'image, coin bas droit).
3. Mise au carré par padding noir.
4. Redimensionnement 224×224.
5. Augmentation (train uniquement) : flip horizontal, affine légère, jitter luminosité/contraste.
6. Normalisation avec les statistiques du train (CNN scratch) ou ImageNet (ResNet18).

---

## Reproductibilité

- Graine fixée (`--seed 42`) sur Python, NumPy, PyTorch et CUDA.
- `torch.backends.cudnn.deterministic = True`.
- Split figé dans `data/eda_local/split_PRIVATE.csv` (non versionné).
- Configuration et versions sauvegardées dans chaque `runs/*/config.json`.
- Test évalué **une seule fois** ; le fichier `results/test_cnn_ensemble.json`
  bloque toute ré-évaluation.

---

## Branches

| Branche | Contenu |
|---|---|
| `main` | Code stable, fusionné après chaque étape |
| `01-exploration` | Notebook EDA |
| `02-pretraitement` | Prétraitement et split |
| `03-cnn-scratch` | CNN from scratch |
| `04-transfer-learning` | ResNet18 gelé et fine-tuning |
| `05-optimisation` | Ensemble et évaluation finale |
| `06-finalisation` | Grad-CAM, application, rapport |

---

## Références

1. Sickles EA, D'Orsi CJ, Bassett LW, et al. *ACR BI-RADS® Mammography*. 5th ed.
   American College of Radiology, 2013. — Définition de l'échelle ACR.

2. Selvaraju RR, Cogswell M, Das A, et al. *Grad-CAM: Visual Explanations from Deep
   Networks via Gradient-based Localization*. ICCV 2017.
   [arXiv:1610.02391](https://arxiv.org/abs/1610.02391) — Méthode d'interprétabilité utilisée.

3. He K, Zhang X, Ren S, Sun J. *Deep Residual Learning for Image Recognition*.
   CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) — Architecture ResNet18.

4. Salehi P, Chalechale A. *Pix2Pix-based Stain-to-Stain Translation: A Solution
   for Robust Stain Normalization in Histopathology Images Analysis*.
   2020 International Conference on Machine Vision and Image Processing (MVIP). — 
   Exemple d'approche transfer learning sur images médicales en niveaux de gris.
