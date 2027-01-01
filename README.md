# Classification d'IRM mammaires : ACR2 à ACR5

Projet académique de Deep Learning : classification d'images IRM mammaires en niveaux de gris en quatre catégories ACR (BI-RADS).

> **Avertissement** : prototype pédagogique, non destiné au diagnostic médical. Les images médicales ne sont pas publiées.

## Structure du dépôt

```
├── app.py                 # Application Gradio (modèles V1)
├── requirements.txt
├── data/README.md         # Les données elles-mêmes ne sont pas versionnées
├── notebooks/             # Sans sorties
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_cnn_scratch.ipynb
│   ├── 04_transfer_learning.ipynb
│   ├── 05_optimization.ipynb      # Fine-tuning et class weights
│   ├── 06_data_v2.ipynb
│   ├── 07_cnn_v2.ipynb
│   ├── 08_transfer_v2.ipynb
│   ├── 08_transfer_v2_kaggle.ipynb
│   └── 09_optimisation_v2.ipynb
├── src/
│   ├── data/              # Lecture des noms, découpage, prétraitement
│   ├── models/            # CNN et ResNet18 (V1), CNN V2
│   ├── training/          # train.py (V1), train_v2.py
│   └── evaluation/        # test.py, test_v2.py, gradcam.py, generate_figures.py
└── results/
    ├── comparaison.md
    ├── journal.md
    ├── test_cnn_ensemble.json
    └── v2/                # Résultats et comparaison V2
```

## Données

Les données sont privées.

- 12 494 images JPG en niveaux de gris 8 bits (311×227 ou 311×226).
- ACR2 : 3 574 ; ACR3 : 4 209 ; ACR4 : 2 670 ; ACR5 : 2 041.
- 36 numéros distincts, 58 couples (classe, numéro), acquisitions W0 à W7, suffixes D et G.
- Découpage V1 groupé par numéro : train 7 405, validation 2 534, test 2 555.

L'identité des patientes n'est pas vérifiée : on suppose que le numéro du nom de fichier identifie la patiente.

Emplacement attendu : `data/dataset2/ACR2` à `ACR5`, et `data/eda_local/split_PRIVATE.csv`.

## Installation

```bash
git clone https://github.com/ahmedboudriga/mri-acr-classification.git
cd mri-acr-classification
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Modèle final et application

Les poids sont fournis séparément. Placer les 4 fichiers dans `runs/cv/scratch_fold0/best.pt` à `runs/cv/scratch_fold3/best.pt`. Les paramètres de normalisation sont inclus dans chaque fichier.

```bash
python app.py
# Ouvrir http://127.0.0.1:7860
```

Le modèle final est la moyenne des probabilités des 4 CNN V1.

## Reproduire les expériences

Les entraînements ont été exécutés sur Google Colab. Le découpage de référence est le fichier `split_PRIVATE.csv` : un recalcul avec les scripts ne le reproduit pas forcément à l'identique. Ne pas l'écraser.

```bash
# Approche 1 : CNN from scratch, pli 0 (répéter pour les plis 1 à 3)
python src/training/train.py --root data --out runs/cv/scratch_fold0 --model scratch --fold 0

# Approche 2 : ResNet18 gelé
python src/training/train.py --root data --out runs/cv/resnet18_fold0 --model resnet18 --fold 0

# Approche 3 : fine-tuning de layer4 et class weights
python src/training/train.py --root data --out runs/cv/resnet18_ft_fold0 --model resnet18_ft --fold 0 --lr 1e-3 --lr-backbone 1e-5
```

Réglages par défaut : 30 époques au maximum, patience 7 sur le macro-F1 de validation, lot de 32, graine 42.

```bash
# Vérifier les 4 CNN sur leurs plis de validation
python src/evaluation/test.py --mode verif
```

Le test a déjà été évalué une seule fois (`python src/evaluation/test.py --mode test`). Le script refuse une nouvelle évaluation tant que `results/test_cnn_ensemble.json` existe.

## Résultats V1

### Validation croisée à 4 plis (moyenne des plis)

| Modèle | Macro-F1 image | Accuracy image |
|---|---|---|
| **CNN from scratch** | **0,249 ± 0,029** | 0,352 |
| ResNet18 gelé | 0,233 ± 0,048 | 0,300 |
| ResNet18 fine-tuning | 0,226 ± 0,028 | 0,307 |

Critère de sélection : macro-F1 image moyen. Le CNN est retenu, sans supériorité nette.

### Test (ensemble des 4 CNN, évaluation unique)

| Métrique | Valeur |
|---|---|
| Accuracy image | 0,188 |
| Macro-F1 image | 0,182 |
| Macro-F1 examen | 0,146 (14 examens) |

Prédire toujours ACR3 donnerait une accuracy de 0,339 : le modèle ne généralise pas.

## Résultats V2 (exploratoires)

| Modèle | Macro-F1 validation |
|---|---|
| CNN V2 (5 blocs) | 0,237 ± 0,043 |
| EfficientNet-B0 gelé | 0,193 ± 0,062 |
| ResNet18 fine-tuning | 0,180 ± 0,014 |

Test V2 : accuracy 0,078, macro-F1 image 0,105, macro-F1 examen 0,000 (13 examens).

V2 utilise un découpage par couple (classe, numéro) et exclut W0. Si un numéro partagé entre classes désigne une même patiente, ce découpage mélange des patientes entre ensembles. V2 a aussi été conçue après observation du test V1. Elle n'est donc pas retenue.

## Limites

Peu de patientes, étiquette d'examen appliquée à chaque coupe (hypothèse), classification image par image. Ce sont les causes probables des faibles performances ; elles n'ont pas été démontrées.

## Architectures V1

- **CNN** : 4 blocs (convolution 3×3, BatchNorm, ReLU, MaxPool) de 32, 64, 128 et 256 filtres, pooling global, Dropout 0,4, couche linéaire. Environ 0,39 M paramètres, entrée 1×224×224.
- **ResNet18 gelé** : préentraîné sur ImageNet, seule la couche finale est entraînée.
- **Fine-tuning** : `layer4` (taux 1e-5) et couche finale (1e-3), class weights.

## Prétraitement V1

Niveaux de gris, masquage du texte incrusté, mise au carré, 224×224, normalisation (statistiques du train pour le CNN, ImageNet pour ResNet18). Augmentation sur le train seul : retournement horizontal, transformation affine légère, luminosité et contraste.

## Références

1. Whitney HM et al. Comparison of Breast MRI Tumor Classification Using Human-Engineered Radiomics, Transfer Learning From Deep Convolutional Neural Networks, and Fusion Methods. https://pmc.ncbi.nlm.nih.gov/articles/PMC8152568/
2. Bakay MS. A hybrid deep learning framework for accurate breast cancer classification using MRI images. https://pmc.ncbi.nlm.nih.gov/articles/PMC13366622/
3. Adam R et al. Deep learning applications to breast cancer detection by magnetic resonance imaging: a literature review. https://pmc.ncbi.nlm.nih.gov/articles/PMC10367400/
4. Brader P et al. Development and external validation of a deep learning-based BI-RADS prediction model for breast MRI. https://pubmed.ncbi.nlm.nih.gov/42804814/

## Grad-CAM

```bash
python src/evaluation/gradcam.py
```

Les exemples viennent du pli de validation 0 : pour les modèles des plis 1 à 3, ces images ont servi à l'entraînement.
