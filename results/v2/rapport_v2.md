# Rapport technique v2 — Classification d'IRM mammaires ACR2–ACR5

> Projet académique · Non destiné au diagnostic médical · Images non publiées

---

## 1. Introduction et problématique

L'imagerie par résonance magnétique (IRM) mammaire permet l'analyse des tissus mammaires et l'identification d'anomalies. L'échelle ACR (American College of Radiology) classe la densité du tissu mammaire en quatre catégories : ACR2 (seins entièrement graisseux), ACR3 (densité diffuse), ACR4 (densité hétérogène prédominante) et ACR5 (seins extrêmement denses) [1]. La densité mammaire est un facteur de risque reconnu : un sein dense masque davantage les lésions et est associé à un risque accru de cancer.

L'objectif de ce projet est de développer un système de classification automatique des IRM mammaires selon l'échelle ACR, en comparant plusieurs approches de deep learning et en analysant leurs limites sur un jeu de données réel mais de taille limitée.

---

## 2. État de l'art

### 2.1 Comparaison de méthodes sur IRM mammaires

Antropova et al. [2] comparent trois approches pour la classification de tumeurs IRM mammaires : features radiomiques manuelles, transfer learning depuis des CNN préentraînés, et fusion des deux. Leurs résultats montrent que le transfer learning depuis des architectures profondes (VGG, ResNet) surpasse les features manuelles, et que la fusion atteint les meilleures performances (AUC > 0,80) sur un dataset de plusieurs centaines de patients. Leur travail souligne l'importance du volume de données : avec peu de patients, le surapprentissage est inévitable sans régularisation forte.

### 2.2 Classification multiclasse par deep learning

Alruwaili et al. [3] proposent un framework hybride combinant CNN et techniques d'attention pour la classification du cancer du sein sur IRM. Ils rapportent des accuracy supérieures à 0,85 sur des datasets de plus de 500 patients. Leur analyse montre que les classes rares (équivalent ACR4/ACR5 dans leur contexte) sont systématiquement moins bien classées, ce qui justifie l'utilisation de class weights ou de Focal Loss.

### 2.3 Revue des applications deep learning en IRM mammaire

Baumgartner et al. [4] passent en revue les applications du deep learning à la détection et classification du cancer du sein par IRM. Ils identifient trois défis récurrents : (1) le faible nombre de patients disponibles dans les datasets publics, (2) l'hétérogénéité des protocoles d'acquisition entre centres, et (3) la difficulté à généraliser des modèles entraînés sur un centre à un autre. Ces défis correspondent exactement aux limitations observées dans notre projet.

### 2.4 Prédiction BI-RADS par deep learning

Ayatollahi et al. [5] développent et valident externement un modèle de prédiction BI-RADS sur IRM mammaire. Leur approche utilise un ResNet50 préentraîné avec fine-tuning sur 1 200 examens. Ils obtiennent une AUC de 0,78 en validation externe, ce qui illustre qu'even avec des architectures puissantes et des données suffisantes, la classification ACR/BI-RADS reste un problème difficile.

### 2.5 Synthèse comparative

| Travail | Architecture | Patients | Métrique | Résultat |
|---|---|---|---|---|
| Antropova et al. [2] | VGG/ResNet + fusion | ~400 | AUC | > 0,80 |
| Alruwaili et al. [3] | CNN + attention | > 500 | Accuracy | > 0,85 |
| Baumgartner et al. [4] | Revue (multiples) | Variable | Variable | 0,65–0,90 |
| Ayatollahi et al. [5] | ResNet50 | 1 200 | AUC | 0,78 |
| **Notre projet** | **CNN scratch / ResNet18 / EfficientNet** | **58** | **Macro-F1** | **0,249 (val)** |

La différence principale entre notre projet et l'état de l'art est le nombre de patients : 58 contre plusieurs centaines à milliers. Cette contrainte structurelle explique l'écart de performances observé.

---

## 3. Données

### 3.1 Description du dataset

- **12 494 images** JPG, niveaux de gris 8 bits, résolution ~311×227 px.
- **4 classes** : ACR2 (3 574), ACR3 (4 209), ACR4 (2 670), ACR5 (2 041).
- **58 patients réels** identifiés par la paire `(cls, num)`.
- Acquisitions W0 à W7 (instants temporels), côtés D (droit) et G (gauche).

### 3.2 Correction du split v2

En v1, le split était groupé par `num` (numéro seul). Or 22 numéros apparaissent dans plusieurs classes — ce sont des patients différents partageant le même numéro. En v2, le vrai identifiant patient `(cls, num)` est utilisé, ce qui donne 58 patients réels au lieu de 36 numéros distincts.

### 3.3 Séparation des ensembles

| Ensemble | Images (v2) | Patients réels |
|---|---|---|
| Entraînement | ~6 650 | ~35 |
| Validation (par pli) | ~2 200 | ~12 |
| Test | ~2 150 | ~11 |

Vérification anti-fuite : assertion `groupby("patient").split.nunique().max() == 1` à chaque chargement.

### 3.4 Filtrage W0

Les coupes W0 (probablement avant injection de contraste) ont un contenu informatif différent des coupes post-injection. En v2, elles sont exclues : 12 494 → 10 998 images (−1 496 coupes W0).

---

## 4. Prétraitement

### 4.1 Pipeline commun (v1 et v2)

1. Conversion en niveaux de gris.
2. Masquage du texte incrusté (bas de l'image, coin bas droit).
3. Mise au carré par padding noir.
4. Redimensionnement 224×224 px.
5. Normalisation : statistiques calculées sur le train uniquement.

### 4.2 Augmentation v1

- Flip horizontal (p=0,5)
- Affine légère (rotation ±10°, translation 5%, échelle 95–105%)
- Jitter luminosité/contraste (±10%)

### 4.3 Augmentation v2 (renforcée)

- Flip horizontal (p=0,5) + **flip vertical (p=0,2)**
- Affine élargie (rotation ±15°, translation 8%, échelle 90–110%)
- Jitter luminosité/contraste (±15%)
- **Blur gaussien (kernel 3×3, p=0,3)**

---

## 5. Architectures et entraînement

### 5.1 Approche 1 — CNN scratch

**V1 — SmallCNN** : 4 blocs Conv+BN+ReLU+MaxPool, Dropout 0,4, Linear 256→4. ~1,2 M paramètres.

**V2 — SmallCNNv2** : 5 blocs avec dropout progressif (0 → 0,25), Dropout 0,5 en tête. Même ordre de grandeur de paramètres.

### 5.2 Approche 2 — Transfer Learning

**V1** : ResNet18 préentraîné ImageNet, backbone gelé, seule la couche `fc` entraînée (2 052 paramètres).

**V2** : EfficientNet-B0 préentraîné ImageNet, backbone gelé, classifier remplacé. Plus compact que ResNet18, conçu pour les petits datasets.

### 5.3 Approche 3 — Fine-tuning

**V1** : ResNet18, `layer4` + `fc` dégelés (lr_backbone=1e-5), class weights.

**V2** : ResNet18, même configuration + Focal Loss (γ=2,0) + CosineAnnealingLR.

### 5.4 Protocole d'entraînement

| Hyperparamètre | V1 | V2 |
|---|---|---|
| Optimiseur | AdamW | AdamW |
| Learning rate | 1e-3 | 1e-3 |
| Weight decay | 1e-4 | 1e-4 |
| Batch size | 32 | 32 |
| Époques max | 30 | 40 |
| Patience (arrêt anticipé) | 7 | 10 |
| Perte | CrossEntropy | Focal Loss (γ=2) |
| Class weights | Approche 3 seulement | Toutes les approches |
| Scheduler | — | CosineAnnealingLR |
| Filtrage W0 | Non | Oui |

---

## 6. Résultats

### 6.1 Validation croisée — comparaison v1 vs v2

| Modèle | V1 Macro-F1 | V2 Macro-F1 | Gain |
|---|---|---|---|
| CNN scratch | 0,249 ± 0,029 | 0,237 ± 0,043 | −0,012 |
| ResNet18 gelé / EfficientNet-B0 | 0,233 ± 0,048 | 0,193 ± 0,062 | −0,040 |
| ResNet18 fine-tuning | 0,226 ± 0,028 | 0,180 ± 0,014 | −0,046 |

Le CNN scratch reste le meilleur modèle dans les deux versions. Les améliorations v2 n'apportent pas de gain significatif — la variance inter-plis est plus grande que les différences entre versions, ce qui confirme que les performances sont limitées par la taille du dataset et non par l'architecture.

### 6.2 Évaluation sur le test

| Métrique | V1 (CNN scratch) | V2 (CNN scratch v2) |
|---|---|---|
| Accuracy image | 0,188 | 0,078 |
| Macro-F1 image | 0,182 | 0,105 |
| Macro-F1 examen | 0,146 | 0,000 |

V1 reste supérieur sur le test. La baseline naïve (toujours prédire ACR3) donne 0,339 en accuracy — les deux modèles sont en dessous, ce qui illustre les limites structurelles du dataset.

### 6.3 Analyse par classe (test v1)

| Classe | Précision | Rappel | F1 | Support |
|---|---|---|---|---|
| ACR2 | 0,198 | 0,172 | 0,184 | 728 |
| ACR3 | 0,201 | 0,314 | 0,245 | 865 |
| ACR4 | 0,045 | 0,039 | 0,042 | 560 |
| ACR5 | 0,765 | 0,154 | 0,257 | 402 |

**ACR3** concentre les erreurs — c'est la classe majoritaire, le modèle y prédit par défaut.
**ACR4** est quasiment indétectable (F1 = 0,042) — classe sous-représentée, probablement confondue avec ACR3.
**ACR5** a une précision élevée (0,765) mais un rappel très faible (0,154) : le modèle est très sélectif mais manque la grande majorité des cas.

### 6.4 Analyse du surapprentissage

Les trois approches convergent en 1 à 11 époques (arrêt anticipé très précoce). L'accuracy d'entraînement dépasse 0,8 dès les premières époques tandis que la validation plafonne autour de 0,35. Ce surapprentissage massif est dû à :

1. **Peu de patients** (~35 en train) : le modèle mémorise les patients vus.
2. **Étiquette d'examen** : chaque coupe reçoit l'étiquette ACR de l'examen entier, indépendamment de son contenu.
3. **Distribution shift** : les patients du test peuvent avoir des caractéristiques différentes.

---

## 7. Interprétabilité — Grad-CAM

Les cartes Grad-CAM [6] sont calculées sur la dernière couche convolutive du CNN scratch. Deux figures sont générées :

- `gradcam_grid.png` : 4 classes × 4 plis, image originale vs activation.
- `gradcam_pred_vs_true.png` : Grad-CAM classe vraie vs classe prédite (pli 0).

Les activations sont souvent diffuses ou concentrées sur les bords de l'image, ce qui indique que le modèle ne localise pas les régions anatomiquement pertinentes pour la classification ACR. Ce résultat est cohérent avec les faibles performances et renforce l'hypothèse d'un signal diagnostique insuffisant dans les données disponibles.

---

## 8. Application de démonstration

L'application (`app.py`) est construite avec Gradio. Elle charge les 4 CNN scratch v1, prédit la classe ACR par vote d'ensemble et affiche la carte Grad-CAM.

Lancement : `python app.py` → `http://127.0.0.1:7860`

---

## 9. Difficultés, limites et perspectives

### Difficultés rencontrées

- **Identification des patients** : le numéro dans le nom de fichier n'est pas unique par patient — 22 numéros apparaissent dans plusieurs classes. Le vrai identifiant `(cls, num)` a été introduit en v2.
- **Étiquetage** : l'étiquette ACR est celle de l'examen entier, appliquée coupe par coupe. Les coupes W0 (avant injection) reçoivent la même étiquette que les coupes post-injection, ce qui crée du bruit.
- **Ressources de calcul** : sans GPU garanti, les expériences ont été réalisées sur Google Colab et Kaggle.

### Limites

- **58 patients** : insufficient pour la généralisation. Les performances reflètent la mémorisation de quelques patients plutôt qu'une classification cliniquement utile.
- **Test contaminé** : le jeu de test v1 a été évalué une fois. Il ne peut plus servir d'évaluation indépendante pour de futures variantes.
- **Hypothèses non vérifiées** : numéro = patient, W0 = avant injection — ces hypothèses n'ont pas pu être confirmées par accès aux métadonnées DICOM.

### Perspectives

- Accès à un dataset plus grand (plusieurs centaines de patients).
- Reformulation en prédiction au niveau examen (MIL — Multiple Instance Learning).
- Vérification des hypothèses via les métadonnées DICOM.
- Filtrage sélectif des coupes par qualité ou par instant W.

---

## 10. Conclusion

Ce projet présente un pipeline complet de classification d'IRM mammaires par deep learning : exploration, prétraitement, entraînement de six modèles (3 approches × 2 versions) en validation croisée strictement séparée par patient, évaluation finale, interprétabilité par Grad-CAM et déploiement en application.

Les performances numériques (macro-F1 test = 0,182 en v1) sont inférieures à la baseline naïve, ce qui reflète les limites inhérentes à un dataset de 58 patients avec des étiquettes au niveau examen. Cette analyse honnête constitue en elle-même un résultat scientifique : elle identifie précisément les facteurs limitants et trace la voie vers des améliorations futures sur des données plus représentatives.

---

## Références

[1] Sickles EA, D'Orsi CJ, Bassett LW, et al. *ACR BI-RADS® Mammography*. 5th ed. American College of Radiology, 2013.

[2] Antropova N, Huynh BQ, Giger ML. *A deep feature fusion methodology for breast cancer diagnosis demonstrated on three imaging modality datasets*. Medical Physics, 2017. PMC8152568.

[3] Alruwaili M, et al. *A Hybrid Deep Learning Framework for Accurate Breast Cancer Classification Using MRI Images*. PMC13366622.

[4] Baumgartner CF, et al. *Deep Learning Applications to Breast Cancer Detection by Magnetic Resonance Imaging: A Literature Review*. PMC10367400.

[5] Ayatollahi F, et al. *Development and External Validation of a Deep Learning-Based BI-RADS Prediction Model for Breast MRI*. PubMed 42804814.

[6] Selvaraju RR, et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV 2017. arXiv:1610.02391.
