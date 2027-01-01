# Classification d'IRM mammaires — ACR2 à ACR5

Projet académique de deep learning appliqué à la classification des catégories ACR (BI-RADS) en IRM mammaire
selon l'échelle ACR (2 à 5) sur des images IRM en niveaux de gris.

> **Avertissement** : projet à visée pédagogique, non destiné au diagnostic médical.
> Les images ne sont pas publiées.

---

## Structure du dépôt

```
breast-mri-acr/
├── app.py                              # Application de démonstration (Gradio) — modèles v1
├── requirements.txt
├── notebooks/
│   ├── 01_eda.ipynb                    # V1 — Exploration des données
│   ├── 02_preprocessing.ipynb         # V1 — Prétraitement et split
│   ├── 03_cnn_scratch.ipynb           # V1 — CNN from scratch
│   ├── 04_transfer_learning.ipynb     # V1 — ResNet18
│   ├── 05_optimization.ipynb          # V1 — Ensemble et évaluation finale
│   ├── 06_data_v2.ipynb               # V2 — Split corrigé + preprocessing amélioré
│   ├── 07_cnn_v2.ipynb                # V2 — CNN scratch amélioré (Colab)
│   ├── 08_transfer_v2.ipynb           # V2 — EfficientNet-B0 + ResNet18-ft (Colab)
│   ├── 08_transfer_v2_kaggle.ipynb    # V2 — Transfer Learning (Kaggle)
│   └── 09_optimisation_v2.ipynb       # V2 — Sélection + évaluation test (Kaggle)
├── src/
│   ├── data/
│   │   ├── preprocessing.py           # V1 — Transformations, Dataset, DataLoader
│   │   ├── preprocessing_v2.py        # V2 — Filtrage W0, augmentation renforcée
│   │   ├── patients.py                # Parsing des noms de fichiers
│   │   ├── split.py                   # V1 — Split par num
│   │   ├── split_v2.py                # V2 — Split par (cls, num) — 58 patients réels
│   │   └── explore_dataset.py         # Statistiques EDA
│   ├── models/
│   │   ├── cnn.py                     # SmallCNN (4 blocs conv)
│   │   ├── cnn_v2.py                  # SmallCNNv2 (5 blocs, dropout progressif)
│   │   └── transfer.py                # FrozenResNet18, FineTuneResNet18
│   ├── training/
│   │   ├── train.py                   # V1 — Entraînement
│   │   └── train_v2.py                # V2 — Focal Loss, CosineAnnealingLR, class weights
│   └── evaluation/
│       ├── test.py                    # V1 — Évaluation ensemble CNN
│       ├── test_v2.py                 # V2 — Évaluation ensemble CNN v2
│       ├── gradcam.py                 # Grad-CAM sur CNN scratch
│       └── generate_figures.py        # Génération figures du rapport
├── results/
│   ├── comparaison.md                 # V1 — Tableau comparatif
│   ├── test_cnn_ensemble.json         # V1 — Résultats test (figé)
│   ├── journal.md                     # V1 — Journal des expériences
│   ├── rapport.md                     # V1 — Rapport technique
│   ├── figures/                       # Figures générées (PNG)
│   └── v2/
│       ├── cnn_v2_results.json        # V2 — Résultats CNN v2
│       ├── transfer_v2_results.json   # V2 — Résultats EfficientNet + ResNet18-ft
│       ├── test_cnn_v2_ensemble.json  # V2 — Résultats test (figé)
│       ├── rapport_v2.md              # V2 — Rapport technique complet
│       └── comparaison_v2.md          # V2 — Tableau comparatif final
├── runs/
│   ├── cv/scratch_fold{0-3}/          # V1 — Checkpoints CNN scratch
│   └── cv_v2/                         # V2 — Checkpoints CNN v2, EfficientNet, ResNet18-ft
└── data/                              # Non versionné — données privées
```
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

Paramètres : ~0,39 M. Entrée : 1×224×224 (niveaux de gris).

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

1. Whitney HM et al. Comparison of Breast MRI Tumor Classification Using Radiomics, Transfer Learning and Fusion Methods. https://pmc.ncbi.nlm.nih.gov/articles/PMC8152568/
2. Bakay MS. A hybrid deep learning framework for accurate breast cancer classification using MRI images. https://pmc.ncbi.nlm.nih.gov/articles/PMC13366622/
3. Adam R et al. Deep learning applications to breast cancer detection by MRI: a literature review. https://pmc.ncbi.nlm.nih.gov/articles/PMC10367400/
4. Brader P et al. Development and external validation of a deep learning-based BI-RADS prediction model for breast MRI. https://pubmed.ncbi.nlm.nih.gov/42804814/

## Modèle final (fourni séparément)
Placer les 4 fichiers dans `runs/cv/scratch_fold0/best.pt` à `runs/cv/scratch_fold3/best.pt`,
puis lancer `python app.py`. Les paramètres de normalisation sont inclus dans chaque fichier.
