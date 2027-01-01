# Classification d'IRM mammaires : ACR2 à ACR5

Projet académique de Deep Learning : classification d'images IRM mammaires en niveaux de gris en quatre catégories ACR BI-RADS (American College of Radiology).

> **Avertissement** : prototype pédagogique, non destiné au diagnostic médical. Les images médicales ne sont pas publiées.

---

## Contexte

L'échelle ACR BI-RADS classe les examens mammaires par niveau de suspicion de malignité :

| Classe | Signification | Suspicion |
|---|---|---|
| ACR2 | Aspect bénin | Très faible |
| ACR3 | Probablement bénin — surveillance recommandée | Faible |
| ACR4 | Anomalie suspecte — biopsie à envisager | Élevée |
| ACR5 | Forte suspicion de malignité | Très élevée |

---

## Structure du dépôt

```
breast-mri-acr/
├── app.py                              # Application Gradio (modèles V1)
├── requirements.txt
├── data/README.md                      # Données non versionnées
├── notebooks/
│   ├── 01_eda.ipynb                    # V1 — Exploration des données
│   ├── 02_preprocessing.ipynb         # V1 — Prétraitement et split
│   ├── 03_cnn_scratch.ipynb           # V1 — CNN from scratch
│   ├── 04_transfer_learning.ipynb     # V1 — ResNet18 gelé et fine-tuning
│   ├── 05_optimization.ipynb          # V1 — Ensemble et évaluation finale
│   ├── 06_data_v2.ipynb               # V2 — Split corrigé + preprocessing amélioré
│   ├── 07_cnn_v2.ipynb                # V2 — CNN scratch amélioré (Colab)
│   ├── 08_transfer_v2.ipynb           # V2 — EfficientNet-B0 + ResNet18-ft (Colab)
│   ├── 08_transfer_v2_kaggle.ipynb    # V2 — Transfer Learning (Kaggle)
│   └── 09_optimisation_v2.ipynb       # V2 — Sélection + évaluation test (Kaggle)
├── src/
│   ├── data/
│   │   ├── explore_dataset.py         # Statistiques EDA
│   │   ├── patients.py                # Parsing des noms de fichiers
│   │   ├── split.py                   # V1 — Split par num
│   │   ├── split_v2.py                # V2 — Split par (cls, num) — 58 patients réels
│   │   ├── preprocessing.py           # V1 — Transformations, Dataset, DataLoader
│   │   └── preprocessing_v2.py        # V2 — Filtrage W0, augmentation renforcée
│   ├── models/
│   │   ├── cnn.py                     # SmallCNN (4 blocs, ~0,39 M paramètres)
│   │   ├── cnn_v2.py                  # SmallCNNv2 (5 blocs, ~0,98 M paramètres)
│   │   └── transfer.py                # FrozenResNet18, FineTuneResNet18
│   ├── training/
│   │   ├── train.py                   # V1 — Entraînement (CrossEntropy, AdamW)
│   │   └── train_v2.py                # V2 — Focal Loss, CosineAnnealingLR, class weights
│   └── evaluation/
│       ├── test.py                    # V1 — Évaluation ensemble CNN (usage unique)
│       ├── test_v2.py                 # V2 — Évaluation ensemble CNN v2
│       ├── gradcam.py                 # Grad-CAM sur CNN scratch
│       └── generate_figures.py        # Génération figures du rapport
├── results/
│   ├── rapport_final.md               # Rapport technique complet (V1 + V2)
│   ├── comparaison.md                 # V1 — Tableau comparatif
│   ├── test_cnn_ensemble.json         # V1 — Résultats test (figé, évalué une fois)
│   ├── journal.md                     # Journal des expériences
│   └── v2/
│       ├── cnn_v2_results.json        # V2 — Résultats CNN v2 (4 plis)
│       ├── transfer_v2_results.json   # V2 — Résultats EfficientNet + ResNet18-ft
│       ├── test_cnn_v2_ensemble.json  # V2 — Résultats test v2 (figé)
│       ├── comparaison_v2.md          # V2 — Tableau comparatif final
│       └── rapport_v2.md              # V2 — Rapport détaillé v2
└── runs/
    ├── cv/                            # V1 — Checkpoints et rapports (non versionnés)
    └── cv_v2/                         # V2 — Checkpoints et rapports (non versionnés)
```

---

## Données

Les données sont privées — non publiées sur GitHub.

- **12 494 images** JPG, niveaux de gris 8 bits, ~311×227 px
- **4 classes** : ACR2 (3 574), ACR3 (4 209), ACR4 (2 670), ACR5 (2 041)
- **58 patients réels** identifiés par la paire `(cls, num)`
- Acquisitions W0 à W7, côtés D et G

Emplacement attendu : `data/dataset2/ACR{2,3,4,5}/` et `data/eda_local/split_PRIVATE.csv`.

---

## Installation

```bash
git clone https://github.com/ahmedboudriga/mri-acr-classification.git
cd mri-acr-classification
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Lancer l'application

Les poids sont fournis séparément. Placer les 4 fichiers dans :
`runs/cv/scratch_fold{0,1,2,3}/best.pt`

```bash
python app.py
# Ouvrir http://127.0.0.1:7860
```

L'application charge les 4 CNN V1, prédit la classe ACR par ensemble et affiche le Grad-CAM.

---

## Reproduire les expériences V1

```bash
# Approche 1 : CNN from scratch, pli 0 (répéter --fold 1 2 3)
python src/training/train.py \
    --root . --out runs/cv/scratch_fold0 --model scratch --fold 0

# Approche 2 : ResNet18 gelé
python src/training/train.py \
    --root . --out runs/cv/resnet18_fold0 --model resnet18 --fold 0

# Approche 3 : fine-tuning layer4 + class weights
python src/training/train.py \
    --root . --out runs/cv/resnet18_ft_fold0 \
    --model resnet18_ft --fold 0 --lr 1e-3 --lr-backbone 1e-5

# Vérifier la cohérence des 4 plis CNN (sans toucher au test)
python src/evaluation/test.py --mode verif

# Évaluation test V1 (usage unique — bloqué si déjà fait)
python src/evaluation/test.py --mode test
```

Hyperparamètres V1 : AdamW lr=1e-3, weight_decay=1e-4, batch=32, max 30 époques, patience=7, graine=42.

---

## Reproduire les expériences V2

Les notebooks V2 sont autosuffisants (Colab ou Kaggle) :

| Notebook | Contenu |
|---|---|
| `06_data_v2.ipynb` | Génère `split_v2_PRIVATE.csv` |
| `07_cnn_v2.ipynb` | Entraîne SmallCNNv2 sur 4 plis (Colab) |
| `08_transfer_v2_kaggle.ipynb` | EfficientNet-B0 + ResNet18-ft (Kaggle) |
| `09_optimisation_v2.ipynb` | Sélection + évaluation test V2 (Kaggle) |

Hyperparamètres V2 : Focal Loss (γ=2), CosineAnnealingLR, class weights sur toutes les approches, filtrage W0, max 40 époques, patience=10.

---

## Résultats V1

### Validation croisée à 4 plis

| Modèle | Macro-F1 image | ± | Accuracy |
|---|---|---|---|
| **CNN from scratch** | **0,249** | **0,029** | **0,352** |
| ResNet18 gelé | 0,233 | 0,048 | 0,300 |
| ResNet18 fine-tuning | 0,226 | 0,028 | 0,307 |

**Décision** : CNN scratch retenu — macro-F1 maximal, variance la plus faible.
**Modèle final** : moyenne des probabilités des 4 CNN (un par pli).

### Test V1 — évaluation unique

| Métrique | Valeur |
|---|---|
| Accuracy image | 0,188 |
| Macro-F1 image | 0,182 |
| Macro-F1 examen | 0,146 (14 examens) |

Matrice de confusion (lignes = vérité, colonnes = prédiction) :
```
         ACR2  ACR3  ACR4  ACR5
ACR2  [  125   593    10     0 ]
ACR3  [  363   272   211    19 ]
ACR4  [   90   448    22     0 ]
ACR5  [   53    39   248    62 ]
```

Baseline naïve (toujours ACR3) : accuracy = 0,339 — supérieure au modèle.
ACR4 est quasiment indétectable (F1 = 0,042). ACR3 est surprédite.

---

## Résultats V2 — Phase d'amélioration

### Améliorations apportées par rapport à V1

| Composant | V1 | V2 |
|---|---|---|
| Identifiant patient | `num` (36 numéros) | `(cls, num)` (58 patients réels) |
| Filtrage W0 | Non | Oui (−1 496 images) |
| Perte | CrossEntropy | Focal Loss (γ=2) |
| Class weights | Approche 3 seulement | Toutes les approches |
| Scheduler LR | — | CosineAnnealingLR |
| Augmentation | Standard | Renforcée (flip vertical, blur) |
| CNN | 4 blocs, ~0,39 M | 5 blocs, ~0,98 M |
| Transfer | ResNet18 | EfficientNet-B0 |

### Validation croisée V2

| Modèle | Macro-F1 val | ± | Gain vs V1 |
|---|---|---|---|
| CNN scratch V2 | 0,237 | 0,043 | −0,012 |
| EfficientNet-B0 gelé | 0,193 | 0,062 | −0,040 |
| ResNet18 fine-tuning V2 | 0,180 | 0,014 | −0,046 |

### Test V2 — évaluation unique

| Métrique | V1 | V2 |
|---|---|---|
| Accuracy image | **0,188** | 0,078 |
| Macro-F1 image | **0,182** | 0,105 |
| Macro-F1 examen | **0,146** | 0,000 |

### Conclusion comparative

**Le CNN scratch V1 reste le meilleur modèle.** Les améliorations V2 n'apportent pas de gain significatif. La variance inter-plis (~0,04) est plus grande que les différences entre versions (~0,01), ce qui confirme que la limite est le dataset (58 patients réels) et non l'architecture ou les hyperparamètres. Aucune des deux versions ne dépasse la baseline naïve sur le test.

---

## Architectures

### SmallCNN V1 (~0,39 M paramètres)
```
Entrée 1×224×224
→ Conv(1→32)+BN+ReLU+MaxPool   → 32×112×112
→ Conv(32→64)+BN+ReLU+MaxPool  → 64×56×56
→ Conv(64→128)+BN+ReLU+MaxPool → 128×28×28
→ Conv(128→256)+BN+ReLU+MaxPool→ 256×14×14
→ AdaptiveAvgPool(1) → Flatten → Dropout(0.4) → Linear(256→4)
```

### SmallCNNv2 (~0,98 M paramètres)
Même structure + 5e bloc Conv(256→256)+BN+ReLU+MaxPool, dropout progressif par bloc.

### ResNet18 gelé
11,18 M paramètres totaux, **2 052 entraînables** (couche fc uniquement).

### ResNet18 fine-tuning
11,18 M paramètres totaux, **~8,40 M entraînables** (layer4 + fc).

---

## Prétraitement

### V1
1. Conversion niveaux de gris
2. Masquage texte incrusté (bas + coin bas droit)
3. Padding carré noir
4. Redimensionnement 224×224
5. Normalisation (stats du train)
6. Augmentation train : flip horizontal, affine ±10°, jitter ±10%

### V2 (différences)
- Filtrage W0 exclu
- Flip vertical ajouté (p=0,2)
- Affine élargie (±15°, 8%, 90–110%)
- Blur gaussien 3×3 (p=0,3)

---

## Reproductibilité

- Graine 42 fixée (Python, NumPy, PyTorch, CUDA)
- `torch.backends.cudnn.deterministic = True`
- Split figé dans `split_PRIVATE.csv` (non versionné)
- Configuration complète dans chaque `runs/*/config.json`
- Test évalué **une seule fois** — le script refuse toute ré-évaluation

---

## Grad-CAM

```bash
python src/evaluation/gradcam.py --root .
# Sorties : results/gradcam/gradcam_grid.png
#           results/gradcam/gradcam_pred_vs_true.png
```

---

## Limites identifiées

1. **58 patients** — le modèle mémorise les patients vus, ne généralise pas
2. **Étiquette d'examen sur chaque coupe** — bruit structurel non résolu
3. **Coupes W0** incluses en V1 (avant injection probable)
4. **Test V1 vu** — ne peut plus servir de référence pour variantes futures

---

## Références

1. Sickles EA et al. *ACR BI-RADS® Mammography*. 5th ed. American College of Radiology, 2013.
2. Whitney HM et al. *Comparison of Breast MRI Tumor Classification Using Human-Engineered Radiomics, Transfer Learning From Deep CNN, and Fusion Methods*. https://pmc.ncbi.nlm.nih.gov/articles/PMC8152568/
3. Bakay MS. *A Hybrid Deep Learning Framework for Accurate Breast Cancer Classification Using MRI Images*. https://pmc.ncbi.nlm.nih.gov/articles/PMC13366622/
4. Adam R et al. *Deep Learning Applications to Breast Cancer Detection by MRI: A Literature Review*. https://pmc.ncbi.nlm.nih.gov/articles/PMC10367400/
5. Brader P et al. *Development and External Validation of a Deep Learning-Based BI-RADS Prediction Model for Breast MRI*. https://pubmed.ncbi.nlm.nih.gov/42804814/
