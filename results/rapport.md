# Rapport technique — Classification d'IRM mammaires ACR2–ACR5

> Projet académique · Non destiné au diagnostic médical · Images non publiées

---

## 1. Introduction

L'échelle ACR (American College of Radiology) classe la densité du tissu mammaire
en quatre catégories : ACR2 (seins graisseux), ACR3 (densité diffuse), ACR4
(densité hétérogène prédominante) et ACR5 (seins extrêmement denses) [1].
La densité mammaire est un facteur de risque reconnu : un sein dense masque
davantage les lésions à l'imagerie et est associé à un risque accru de cancer [1].

L'objectif de ce projet est d'explorer la faisabilité de la classification
automatique de la densité ACR à partir d'IRM mammaires en niveaux de gris,
en comparant trois approches de deep learning dans un cadre académique contrôlé.

---

## 2. Données

### 2.1 Description

- **12 494 images** JPG, niveaux de gris 8 bits, résolution ~311×227 px.
- **4 classes** : ACR2 (3 574 images), ACR3 (4 209), ACR4 (2 670), ACR5 (2 041).
- **36 numéros de patiente** supposés (hypothèse : numéro = patient, non vérifiée).
- Acquisitions W0 à W7 (instants temporels), côtés D et G.
- 22 numéros présents dans plusieurs classes.
- Aucune image retirée après nettoyage (aucun doublon exact détecté).

### 2.2 Hypothèses et incertitudes

L'étiquette ACR est celle de l'examen entier, appliquée à chaque coupe
individuellement. Les coupes W0 (probablement avant injection de contraste)
ont un contenu informatif différent des coupes post-injection mais ont été
conservées. Ces deux points constituent des sources de bruit structurel.

### 2.3 Séparation des ensembles

Le découpage est réalisé **par numéro de patiente** (aucune fuite entre
entraînement et évaluation). L'algorithme `StratifiedGroupKFold` de scikit-learn
est appliqué en deux niveaux :

1. Isolation du test (20 % des images) sur 200 graines, en retenant celle qui
   minimise l'écart aux proportions de classes globales.
2. Découpage du reste en 4 plis de validation croisée selon le même critère.

| Ensemble | Images | Examens |
|---|---|---|
| Entraînement | 7 405 | — |
| Validation (par pli) | ~2 500 | ~11–15 |
| Test | 2 555 | 14 |

Une assertion vérifie à chaque chargement qu'aucun numéro de patiente n'apparaît
dans deux ensembles différents.

---

## 3. Prétraitement

Le prétraitement est identique pour les trois approches (sauf la normalisation).

1. **Conversion en niveaux de gris** (image déjà en L, conversion explicite).
2. **Masquage du texte incrusté** : deux zones rectangulaires dans le bas de
   l'image sont mises à zéro (pixels noirs).
3. **Mise au carré** : padding symétrique par des zéros pour obtenir une image
   carrée sans déformation.
4. **Redimensionnement** : 224×224 px (interpolation bilinéaire, `antialias=True`).
5. **Normalisation** :
   - CNN scratch : moyenne et écart-type calculés sur le train uniquement.
   - ResNet18 : statistiques ImageNet (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
     canal gris dupliqué en 3 canaux.
6. **Augmentation** (entraînement uniquement) :
   - Flip horizontal aléatoire (p=0.5).
   - Transformation affine légère (rotation ±10°, translation 5%, échelle 95–105%).
   - Jitter de luminosité et contraste (±10 %).

---

## 4. Modèles et entraînement

### 4.1 Approche 1 — CNN from scratch (SmallCNN)

Architecture séquentielle à 4 blocs convolutifs :

```
Entrée : 1×224×224
Bloc 1 : Conv(1→32, 3×3) + BN + ReLU + MaxPool2d(2)  → 32×112×112
Bloc 2 : Conv(32→64)  + BN + ReLU + MaxPool2d(2)      → 64×56×56
Bloc 3 : Conv(64→128) + BN + ReLU + MaxPool2d(2)      → 128×28×28
Bloc 4 : Conv(128→256)+ BN + ReLU + MaxPool2d(2)      → 256×14×14
AdaptiveAvgPool2d(1) → Flatten → Dropout(0.4) → Linear(256→4)
```

Paramètres totaux : ~0,39 M. Entraînable : ~0,39 M.

### 4.2 Approche 2 — ResNet18 backbone gelé

ResNet18 préentraîné sur ImageNet [3]. Le backbone est entièrement gelé
(aucun gradient ne le traverse) ; seule la couche `fc` (512→4) est entraînée.
Les statistiques de BatchNorm restent figées sur ImageNet.

Paramètres entraînables : 2 052 (couche `fc` uniquement).

### 4.3 Approche 3 — ResNet18 fine-tuning

Même base que l'approche 2, avec `layer4` dégelée.
Poids de classe inversement proportionnels à la fréquence dans le train,
pour compenser le déséquilibre.

Paramètres entraînables : ~8,40 M (layer4 + fc).

### 4.4 Protocole d'entraînement commun

| Hyperparamètre | Valeur |
|---|---|
| Optimiseur | AdamW |
| Learning rate (tête) | 1e-3 |
| Learning rate backbone (approche 3) | 1e-5 |
| Weight decay | 1e-4 |
| Batch size | 32 |
| Époques max | 30 |
| Arrêt anticipé (patience) | 7 époques sans amélioration du macro-F1 val |
| Perte (entraînement) | CrossEntropyLoss (avec class weights pour approche 3) |
| Perte (validation) | CrossEntropyLoss sans weights (comparaison équitable) |
| AMP | Activé sur GPU, désactivé sur CPU |

Reproductibilité : graine 42 fixée sur Python, NumPy et PyTorch. Configuration
complète sauvegardée dans `runs/*/config.json`.

---

## 5. Métriques et évaluation

**Métriques principales** :
- **Macro-F1 image** : F1 moyenné sur les 4 classes, poids égaux. Critère de
  sélection du modèle (robuste au déséquilibre).
- **Accuracy image** : fraction d'images correctement classées.
- **Macro-F1 examen** : les probabilités par image sont moyennées par examen
  `(cls, num, suffix)` avant prédiction.

**Validation croisée** : 4 plis, séparés par patiente. Le test est exclu de
toutes les décisions. Le meilleur modèle (macro-F1 val maximum sur chaque pli)
est sauvegardé et utilisé dans l'ensemble final.

**Modèle final** : moyenne non pondérée des probabilités softmax des 4 CNN
scratch (un par pli). Cette stratégie d'ensemble réduit la variance par rapport
à un modèle unique.

---

## 6. Résultats

### 6.1 Validation croisée (test non évalué)

| Modèle | Macro-F1 moy. | Écart-type | Accuracy moy. | Macro-F1 examen |
|---|---|---|---|---|
| **CNN scratch** | **0,249** | **±0,029** | **0,352** | 0,237 ± 0,010 |
| ResNet18 gelé | 0,233 | ±0,048 | 0,300 | 0,187 ± 0,093 |
| ResNet18 fine-tuning | 0,226 | ±0,028 | 0,307 | 0,205 ± 0,066 |

**Décision** : CNN scratch retenu (macro-F1 image maximal, variance la plus faible).

### 6.2 Évaluation sur le test (unique)

Le test a été évalué **une seule fois**, après fixation du modèle final.

| Classe | Précision | Rappel | F1 | Support |
|---|---|---|---|---|
| ACR2 | 0,198 | 0,172 | 0,184 | 728 |
| ACR3 | 0,201 | 0,314 | 0,245 | 865 |
| ACR4 | 0,045 | 0,039 | 0,042 | 560 |
| ACR5 | 0,765 | 0,154 | 0,257 | 402 |
| **Macro avg** | 0,302 | 0,170 | **0,182** | 2 555 |

**Accuracy image** : 0,188  
**Macro-F1 examen** : 0,146 (14 examens)

Matrice de confusion (lignes = vérité, colonnes = prédiction) :

```
         ACR2  ACR3  ACR4  ACR5
ACR2  [  125   593    10     0 ]
ACR3  [  363   272   211    19 ]
ACR4  [   90   448    22     0 ]
ACR5  [   53    39   248    62 ]
```

Observations :
- ACR3 est surprédit (concentre la majorité des erreurs, classe majoritaire dans le train).
- ACR4 est quasiment indétectable (22 vrais positifs sur 560).
- ACR5 bénéficie d'une précision élevée (0,765) mais un rappel très faible (0,154) :
  le modèle est très sélectif mais manque la grande majorité des cas ACR5.
- La baseline naïve (toujours prédire ACR3) donne une accuracy de 0,339 — supérieure
  à l'accuracy du modèle (0,188). Cela illustre que le modèle n'a pas appris un
  signal discriminant fiable.

### 6.3 Analyse du surapprentissage

Les trois approches montrent un surapprentissage fort :
- Les modèles convergent en 1 à 11 époques (arrêt anticipé très précoce).
- L'accuracy d'entraînement dépasse systématiquement 0,8 dans les premières époques,
  tandis que la validation plafonne autour de 0,35.
- La chute du test (0,188) par rapport à la validation (0,352) suggère une variance
  élevée liée au faible nombre de patientes.

Causes probables identifiées :
1. **Jeu de données structurellement limité** : 36 patientes, ~5–6 par classe en train.
2. **Bruit d'étiquetage** : étiquette d'examen appliquée coupe par coupe.
3. **Distribution shift** : les 14 examens du test représentent des patients non vus,
   dont la distribution peut différer de l'entraînement.

---

## 7. Interprétabilité — Grad-CAM

Les cartes Grad-CAM [2] sont calculées sur la dernière couche convolutive
(`features.3[0]`) du CNN scratch, pour la classe vraie et la classe prédite.

Les figures générées (`results/gradcam/`) montrent :
- **`gradcam_grid.png`** : 4 classes × 4 plis, image originale vs activation.
- **`gradcam_pred_vs_true.png`** : pour chaque classe, Grad-CAM de la classe vraie
  vs Grad-CAM de la classe prédite (pli 0).

Les activations sont souvent diffuses ou concentrées sur les bords, indiquant que
le modèle n'a pas appris à localiser les régions anatomiquement pertinentes pour
la classification ACR. Ce résultat est cohérent avec les faibles performances
mesurées et renforce l'hypothèse d'un signal insuffisant dans les données disponibles.

---

## 8. Application de démonstration

L'application (`app.py`) est construite avec Gradio. Elle :
1. Charge les 4 CNN scratch (checkpoints `runs/cv/scratch_fold{0-3}/best.pt`).
2. Accepte une image JPG/PNG en entrée.
3. Prétraite l'image avec le pipeline standard (masquage, padding, 224×224, normalisation).
4. Calcule la moyenne des probabilités softmax des 4 modèles.
5. Affiche les probabilités par classe et la carte Grad-CAM du pli 0.

Lancement : `python app.py` → `http://127.0.0.1:7860`

---

## 9. Discussion

### Ce qui fonctionne

- Le pipeline complet (prétraitement → entraînement → évaluation → Grad-CAM → application) est opérationnel et reproductible.
- La séparation par patiente est correctement implémentée et vérifiée par assertion.
- L'évaluation sur le test a été réalisée une seule fois, conformément aux bonnes pratiques.
- L'ensemble de 4 modèles est plus stable qu'un modèle unique (variance réduite).

### Limites

Le jeu de données est trop petit pour que le deep learning généralise : avec 36 patientes
et une étiquette d'examen appliquée à chaque coupe, aucune des trois architectures
testées n'a pu dépasser une baseline triviale sur le test.

La résolution de ce problème nécessiterait soit un jeu de données plus grand (centaines
de patientes), soit une reformulation de la tâche (prédiction au niveau examen,
annotation par coupe, ou approche semi-supervisée).

### Perspectives

- Filtrage des coupes W0 (avant injection) pour réduire le bruit.
- Agrégation de la perte au niveau examen pendant l'entraînement (MIL-like).
- Vérification de l'hypothèse numéro = patient par accès aux métadonnées DICOM.

---

## 10. Conclusion

Ce projet démontre la mise en œuvre complète d'un pipeline de classification
d'images médicales par deep learning : exploration, prétraitement, entraînement
de trois architectures en validation croisée strictement séparée par patiente,
sélection du modèle, évaluation finale unique, interprétabilité par Grad-CAM
et déploiement en application.

Les performances numériques (macro-F1 test = 0,182) sont inférieures à la
baseline naïve, ce qui illustre les limites inhérentes à un jeu de données de
36 patientes avec des étiquettes au niveau examen. Cette analyse honnête des
résultats constitue en elle-même un résultat scientifique : elle identifie les
facteurs limitants et ouvre la voie à des travaux futurs sur des données plus
représentatives.

---

## Références

[1] Sickles EA, D'Orsi CJ, Bassett LW, et al. *ACR BI-RADS® Mammography*. 5th ed.
American College of Radiology, 2013.

[2] Selvaraju RR, Cogswell M, Das A, et al. *Grad-CAM: Visual Explanations from
Deep Networks via Gradient-based Localization*. ICCV 2017.
arXiv:1610.02391.

[3] He K, Zhang X, Ren S, Sun J. *Deep Residual Learning for Image Recognition*.
CVPR 2016. arXiv:1512.03385.

[4] Salehi P, Chalechale A. *Pix2Pix-based Stain-to-Stain Translation: A Solution
for Robust Stain Normalization in Histopathology Images Analysis*.
MVIP 2020.
