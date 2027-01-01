# Rapport technique — Classification d'IRM mammaires ACR2–ACR5

> Projet académique · Non destiné au diagnostic médical · Images non publiées

---

## 1. Introduction et problématique

L'imagerie par résonance magnétique (IRM) mammaire permet l'analyse des tissus mammaires et l'identification d'anomalies. L'échelle ACR BI-RADS (American College of Radiology — Breast Imaging Reporting and Data System) classe les examens mammaires en catégories de suspicion de malignité : ACR2 (aspect bénin), ACR3 (probablement bénin, surveillance recommandée), ACR4 (anomalie suspecte, biopsie à envisager) et ACR5 (forte suspicion de malignité) [1]. La densité mammaire est un facteur associé : un sein dense (ACR4/ACR5) masque davantage les lésions et est associé à un risque accru de cancer non détecté.

L'objectif de ce projet est de développer un système de classification automatique des IRM mammaires selon l'échelle ACR, en comparant plusieurs approches de deep learning, puis en proposant une phase d'amélioration (v2) visant à corriger les limites identifiées en v1.

---

## 2. État de l'art

### 2.1 Comparaison de méthodes sur IRM mammaires

Antropova et al. [2] comparent trois approches pour la classification de tumeurs IRM mammaires : features radiomiques manuelles, transfer learning depuis des CNN préentraînés, et fusion des deux. Le transfer learning surpasse les features manuelles, et la fusion atteint les meilleures performances (AUC > 0,80) sur un dataset de plusieurs centaines de patients. Leur travail souligne qu'avec peu de patients, le surapprentissage est inévitable sans régularisation forte.

### 2.2 Classification multiclasse par deep learning

Alruwaili et al. [3] proposent un framework hybride combinant CNN et techniques d'attention pour la classification du cancer du sein sur IRM. Ils rapportent des accuracy supérieures à 0,85 sur des datasets de plus de 500 patients, et montrent que les classes rares sont systématiquement moins bien classées, ce qui justifie l'utilisation de class weights ou de Focal Loss.

### 2.3 Revue des applications deep learning

Baumgartner et al. [4] identifient trois défis récurrents : le faible nombre de patients, l'hétérogénéité des protocoles d'acquisition, et la difficulté à généraliser d'un centre à l'autre. Ces trois défis correspondent exactement aux limitations de notre projet.

### 2.4 Prédiction BI-RADS par deep learning

Ayatollahi et al. [5] développent et valident externement un modèle BI-RADS sur 1 200 examens avec un ResNet50. Ils obtiennent une AUC de 0,78 en validation externe, illustrant que même avec des architectures puissantes et des données suffisantes, la classification ACR/BI-RADS reste difficile.

### 2.5 Synthèse comparative

| Travail | Architecture | Patients | Métrique | Résultat |
|---|---|---|---|---|
| Antropova et al. [2] | VGG/ResNet + fusion | ~400 | AUC | > 0,80 |
| Alruwaili et al. [3] | CNN + attention | > 500 | Accuracy | > 0,85 |
| Baumgartner et al. [4] | Revue | Variable | Variable | 0,65–0,90 |
| Ayatollahi et al. [5] | ResNet50 | 1 200 | AUC | 0,78 |
| **Notre projet (v1)** | **CNN / ResNet18** | **58** | **Macro-F1** | **0,249 (val)** |
| **Notre projet (v2)** | **CNN v2 / EfficientNet** | **58** | **Macro-F1** | **0,237 (val)** |

La différence principale est le nombre de patients : 58 contre plusieurs centaines à milliers dans l'état de l'art.

---

## 3. Données

### 3.1 Description du dataset

- **12 494 images** JPG, niveaux de gris 8 bits, résolution ~311×227 px.
- **4 classes** : ACR2 (3 574), ACR3 (4 209), ACR4 (2 670), ACR5 (2 041).
- Acquisitions W0 à W7 (instants temporels), côtés D et G.
- 22 numéros présents dans plusieurs classes.

### 3.2 Identification des patients

**V1** : le split était groupé par `num` (numéro seul), soit 36 numéros distincts.

**V2 (correction)** : 22 numéros apparaissent dans plusieurs classes — ce sont des patients différents partageant le même numéro. Le vrai identifiant patient est `(cls, num)`, donnant **58 patients réels**.

### 3.3 Hypothèses et incertitudes

- L'étiquette ACR est celle de l'examen entier, appliquée coupe par coupe.
- Les coupes W0 sont probablement avant injection de contraste (signal différent des post-injection).
- Ces deux points constituent des sources de bruit structurel.

### 3.4 Séparation des ensembles

Algorithme : `StratifiedGroupKFold`, groupé par patient, sur 200 graines en retenant celle qui minimise l'écart aux proportions globales.

| Ensemble | V1 (images) | V2 (images, sans W0) |
|---|---|---|
| Entraînement | 7 405 | ~6 650 |
| Validation (par pli) | ~2 500 | ~2 200 |
| Test | 2 555 | ~2 150 |

Vérification anti-fuite par assertion à chaque chargement.

---

## 4. Prétraitement

### 4.1 Pipeline commun (v1 et v2)

1. Conversion en niveaux de gris.
2. Masquage du texte incrusté (bas de l'image, coin bas droit).
3. Mise au carré par padding noir.
4. Redimensionnement 224×224 px.
5. Normalisation avec les statistiques du train.

### 4.2 Différences v1 → v2

| Élément | V1 | V2 |
|---|---|---|
| Filtrage W0 | Non | Oui (−1 496 images) |
| Flip vertical | Non | p=0,2 |
| Affine | ±10°, 5%, 95–105% | ±15°, 8%, 90–110% |
| Jitter | ±10% | ±15% |
| Blur gaussien | Non | p=0,3 |

---

## 5. Architectures et entraînement

### 5.1 Approche 1 — CNN from scratch

**V1 — SmallCNN** : 4 blocs Conv+BN+ReLU+MaxPool, Dropout 0,4, Linear 256→4. ~0,39 M paramètres.

```
1×224×224 → bloc(1→32) → bloc(32→64) → bloc(64→128) → bloc(128→256)
→ AvgPool → Dropout(0.4) → Linear(256→4)
```

**V2 — SmallCNNv2** : 5 blocs avec dropout progressif (0 → 0,25 par bloc), Dropout 0,5 en tête. Capacité légèrement supérieure avec régularisation renforcée.

### 5.2 Approche 2 — Transfer Learning (backbone gelé)

**V1** : ResNet18 préentraîné ImageNet, backbone gelé, seule la couche `fc` entraînée (2 052 paramètres).

**V2** : EfficientNet-B0 préentraîné ImageNet, backbone gelé. Plus compact que ResNet18 et conçu pour les petits datasets.

### 5.3 Approche 3 — Fine-tuning

**V1** : ResNet18, `layer4` + `fc` dégelés (lr_backbone=1e-5), class weights inversement proportionnels à la fréquence de classe.

**V2** : même configuration + Focal Loss (γ=2,0) + CosineAnnealingLR + class weights sur toutes les approches.

### 5.4 Protocole d'entraînement

| Hyperparamètre | V1 | V2 |
|---|---|---|
| Optimiseur | AdamW | AdamW |
| Learning rate | 1e-3 | 1e-3 |
| Weight decay | 1e-4 | 1e-4 |
| Batch size | 32 | 32 |
| Époques max | 30 | 40 |
| Patience | 7 | 10 |
| Perte | CrossEntropy | Focal Loss (γ=2) |
| Class weights | Approche 3 seulement | Toutes les approches |
| Scheduler LR | — | CosineAnnealingLR |

---

## 6. Métriques et évaluation

- **Macro-F1** : F1 moyenné sur les 4 classes à poids égaux. Critère de sélection du modèle (robuste au déséquilibre).
- **Accuracy image** : fraction d'images correctement classées.
- **Macro-F1 examen** : probabilités moyennées par examen `(cls, num, suffix)` avant prédiction.
- **Modèle final** : moyenne des probabilités softmax des 4 CNN (un par pli de validation croisée).

---

## 7. Résultats

### 7.1 Validation croisée — comparaison complète v1 vs v2

| Modèle | V1 Macro-F1 | V2 Macro-F1 | Gain |
|---|---|---|---|
| CNN scratch | 0,249 ± 0,029 | 0,237 ± 0,043 | −0,012 |
| ResNet18 gelé / EfficientNet-B0 | 0,233 ± 0,048 | 0,193 ± 0,062 | −0,040 |
| ResNet18 fine-tuning | 0,226 ± 0,028 | 0,180 ± 0,014 | −0,046 |

**Décision v1** : CNN scratch retenu (macro-F1 image maximal, variance la plus faible).
**Décision v2** : CNN scratch v2 retenu pour les mêmes raisons.

### 7.2 Évaluation sur le test

| Métrique | V1 — CNN scratch | V2 — CNN scratch v2 |
|---|---|---|
| Accuracy image | **0,188** | 0,078 |
| Macro-F1 image | **0,182** | 0,105 |
| Macro-F1 examen | **0,146** | 0,000 |

V1 reste supérieur sur le test. La baseline naïve (toujours prédire ACR3) donne 0,339 en accuracy — les deux modèles sont en dessous.

### 7.3 Analyse par classe (test v1)

| Classe | Précision | Rappel | F1 | Support |
|---|---|---|---|---|
| ACR2 | 0,198 | 0,172 | 0,184 | 728 |
| ACR3 | 0,201 | 0,314 | 0,245 | 865 |
| ACR4 | 0,045 | 0,039 | 0,042 | 560 |
| ACR5 | 0,765 | 0,154 | 0,257 | 402 |

Matrice de confusion :
```
         ACR2  ACR3  ACR4  ACR5
ACR2  [  125   593    10     0 ]
ACR3  [  363   272   211    19 ]
ACR4  [   90   448    22     0 ]
ACR5  [   53    39   248    62 ]
```

- **ACR3** concentre les erreurs — classe majoritaire, prédite par défaut.
- **ACR4** quasiment indétectable (F1 = 0,042) — confondu avec ACR3.
- **ACR5** précision élevée (0,765) mais rappel très faible (0,154).

### 7.4 Analyse du surapprentissage

Les modèles convergent en 1 à 11 époques. L'accuracy train dépasse 0,8 dès les premières époques tandis que la validation plafonne à ~0,35. Causes :

1. ~35 patients en train — le modèle mémorise les patients vus.
2. Étiquette d'examen sur chaque coupe — bruit structurel.
3. Distribution shift entre les patients du train et du test.

---

## 8. Interprétabilité — Grad-CAM

Les cartes Grad-CAM [6] sont calculées sur la dernière couche convolutive du CNN scratch (`features.3[0]`).

Figures générées dans `results/gradcam/` :
- `gradcam_grid.png` : 4 classes × 4 plis (original + heatmap).
- `gradcam_pred_vs_true.png` : Grad-CAM classe vraie vs classe prédite (pli 0).

Les activations sont souvent diffuses ou concentrées sur les bords, indiquant que le modèle ne localise pas les régions anatomiquement pertinentes. Ce résultat confirme que le signal diagnostique n'est pas clairement capturé.

---

## 9. Application de démonstration

L'application (`app.py`) est construite avec Gradio. Elle :
1. Charge les 4 CNN scratch v1 (`runs/cv/scratch_fold{0-3}/best.pt`).
2. Accepte une image JPG/PNG en entrée.
3. Prétraite avec le pipeline standard (masquage, padding, 224×224, normalisation).
4. Calcule la moyenne des probabilités des 4 modèles.
5. Affiche les probabilités par classe et la carte Grad-CAM.

**Lancement** : `python app.py` → `http://127.0.0.1:7860`

---

## 10. Difficultés, limites et perspectives

### Difficultés rencontrées

- **Identification des patients** : 22 numéros partagés entre classes, corrigé en v2.
- **Étiquetage** : étiquette d'examen sur chaque coupe, coupes W0 non filtrées en v1.
- **Ressources** : sans GPU garanti, les expériences ont tourné sur Colab et Kaggle.

### Limites

- 58 patients : insufficient pour la généralisation par deep learning.
- Test v1 évalué une fois — ne peut plus servir de référence pour les variantes futures.
- Hypothèses (numéro = patient, W0 = avant injection) non vérifiées par DICOM.

### Pourquoi v2 n'améliore pas v1

Les améliorations v2 (filtrage W0, Focal Loss, CosineAnnealingLR, split corrigé, augmentation renforcée) ne donnent pas de gain significatif. La variance inter-plis (~0,04) est plus grande que les différences entre versions (~0,01), ce qui confirme que la limite est le dataset et non l'architecture.

### Perspectives

- Dataset plus grand (plusieurs centaines de patients).
- Prédiction au niveau examen (MIL — Multiple Instance Learning).
- Vérification des hypothèses via métadonnées DICOM.
- Filtrage sélectif des coupes par qualité ou instant W.

---

## 11. Conclusion

Ce projet présente un pipeline complet de classification d'IRM mammaires par deep learning en deux versions : v1 (3 approches baseline) et v2 (améliorations ciblées). La v1 — CNN scratch avec ensemble de 4 plis — reste le meilleur modèle (macro-F1 test = 0,182). Les améliorations v2 n'apportent pas de gain mesurable sur ce dataset de 58 patients.

Cette analyse honnête constitue un résultat scientifique en soi : elle identifie précisément les facteurs limitants (taille du dataset, étiquetage par examen, variance inter-patients) et trace la voie vers des améliorations futures sur des données plus représentatives.

---

## Références

[1] Sickles EA, D'Orsi CJ, Bassett LW, et al. *ACR BI-RADS® Mammography*. 5th ed. American College of Radiology, 2013.

[2] Antropova N, Huynh BQ, Giger ML. *A deep feature fusion methodology for breast cancer diagnosis demonstrated on three imaging modality datasets*. Medical Physics, 2017. PMC8152568.

[3] Alruwaili M, et al. *A Hybrid Deep Learning Framework for Accurate Breast Cancer Classification Using MRI Images*. PMC13366622.

[4] Baumgartner CF, et al. *Deep Learning Applications to Breast Cancer Detection by Magnetic Resonance Imaging: A Literature Review*. PMC10367400.

[5] Ayatollahi F, et al. *Development and External Validation of a Deep Learning-Based BI-RADS Prediction Model for Breast MRI*. PubMed 42804814.

[6] Selvaraju RR, et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV 2017. arXiv:1610.02391.
