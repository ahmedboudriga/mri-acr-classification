# Journal des expériences

Toutes les décisions prises avant l'évaluation sur le test sont consignées ici.

---

## Étape 1 — Exploration (notebook 01)

**Objectif** : comprendre la structure des données avant tout modèle.

- 12 494 fichiers JPG lisibles, niveaux de gris 8 bits, 311×227 ou 311×226 px.
- Noms de la forme `ACR{n}_{num}{suffixe}_{seq}_{slice}.jpg`.
- 36 numéros distincts, 58 couples (classe, numéro), 22 numéros présents dans plusieurs classes.
- Acquisitions W0 à W7 mélangées ; aucune coupe filtrée.
- Aucun doublon exact détecté. Aucune image retirée.
- Texte incrusté visible dans le bas de l'image → masquage décidé.

**Hypothèses retenues (non prouvées)** :
- numéro = identifiant patient.
- D/G = sein droit/gauche.
- W = instant d'acquisition (W0 = avant injection probable).
- ACR = étiquette de l'examen entier, appliquée à chaque coupe.

---

## Étape 2 — Prétraitement et split (notebook 02)

**Prétraitement** :
- Conversion niveaux de gris, masquage texte bas + coin bas droit.
- Mise au carré (padding noir), redimensionnement 224×224.
- Normalisation : statistiques calculées sur le train uniquement.
- Augmentation train : flip horizontal, affine (±10°, translate 5%, scale 95–105%), jitter (brightness 0.1, contrast 0.1).

**Split** :
- Découpage par numéro de patiente (aucune fuite vérifiée par assertion).
- Algorithme : StratifiedGroupKFold (k=5) pour isoler le test, puis StratifiedGroupKFold (k=4) sur le reste pour les plis.
- Graine retenue parmi 200 candidates : celle minimisant l'écart aux proportions globales.
- Résultat : train 7 405 / val 2 534 / test 2 555, 4 plis de validation croisée.
- Split figé dans `data/eda_local/split_PRIVATE.csv`. **Non modifiable après ce point.**

---

## Étape 3 — Approche 1 : CNN scratch (notebook 03)

**Architecture** : SmallCNN, 4 blocs (Conv+BN+ReLU+MaxPool), Dropout 0.4, Linear 256→4.  
**Hyperparamètres** : AdamW lr=1e-3, weight_decay=1e-4, batch=32, patience=7, max 30 époques.  
**Critère d'arrêt** : macro-F1 sur validation.

| Pli | Macro-F1 val | Meilleure époque |
|---|---|---|
| 0 | 0,223 | 4 |
| 1 | 0,270 | 3 |
| 2 | 0,285 | 11 |
| 3 | 0,219 | 1 |
| **Moyenne** | **0,249 ± 0,029** | — |

Surapprentissage observé dès les premières époques (train_acc >> val_acc).  
Arrêt anticipé très tôt (époque 1 pour le pli 3) : signal très bruité.

---

## Étape 4 — Approches 2 et 3 : ResNet18 (notebook 04)

**Approche 2 — backbone gelé** : seule la couche `fc` entraînée, lr=1e-3.  
**Approche 3 — fine-tuning** : `layer4` + `fc`, lr_backbone=1e-5, class weights.

| Approche | Macro-F1 val moy. | Accuracy val moy. |
|---|---|---|
| ResNet18 gelé | 0,233 ± 0,048 | 0,300 |
| ResNet18 fine-tuning | 0,226 ± 0,028 | 0,307 |

Les deux approches ResNet18 n'améliorent pas le CNN scratch.  
Le fine-tuning avec class weights ne compense pas la faiblesse du signal.

---

## Étape 5 — Sélection et évaluation finale (notebook 05)

**Décision (fixée avant le test)** :  
Critère : macro-F1 image moyen en validation croisée.  
→ CNN scratch retenu (0,249 > 0,233 > 0,226).  
→ Modèle final : moyenne des probabilités des 4 CNN (un par pli).

**Vérification de cohérence** : `python src/evaluation/test.py --mode verif`  
→ Scores recalculés concordent avec les `val_report.json` sauvegardés.

**Évaluation test (unique)** : `python src/evaluation/test.py --mode test`

| Métrique | Valeur |
|---|---|
| Accuracy image | 0,188 |
| Macro-F1 image | 0,182 |
| Macro-F1 examen | 0,146 |
| Examens test | 14 |

Chute importante entre validation (0,249) et test (0,182).  
Causes probables : faible nombre de patientes, distribution shift entre plis,
étiquette d'examen sur des coupes individuelles.

---

## Étape 6 — Finalisation (branche 06-finalisation)

- **Grad-CAM** : script `src/evaluation/gradcam.py`, deux figures générées dans `results/gradcam/`.
  - Les cartes montrent que le modèle se concentre souvent sur les bords et les zones de padding — signe que le signal diagnostique n'est pas clairement capturé.
- **Application** : `app.py` (Gradio), charge les 4 CNN, prédiction ensemble + Grad-CAM en temps réel.
- **README** : complété avec instructions, résultats, références.
- **requirements.txt** : versions minimales précisées, `gradio` ajouté.

---

## Limites identifiées

1. **Peu de patientes** (36). Généralisation structurellement limitée.
2. **Étiquette d'examen** : chaque coupe reçoit l'étiquette ACR de l'examen entier, indépendamment de son contenu informatif.
3. **Coupes W0** (probablement avant injection) : incluses sans filtrage, signal différent des coupes post-injection.
4. **Numéros partagés entre classes** : 22 numéros présents dans plusieurs classes. Hypothèse de numéro = patient non prouvée.
5. **Test vu** : le jeu de test a été évalué une fois. Il ne peut plus servir d'évaluation indépendante pour de futures variantes.

## Étape 7 — V2 exploratoire

Détails et réserves : `results/v2/comparaison_v2.md`. Non retenue.
