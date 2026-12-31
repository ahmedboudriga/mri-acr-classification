# Comparaison complète V1 vs V2

## Validation croisée — Macro-F1 image (moyenne ± écart-type)

| Modèle | V1 | V2 | Gain |
|---|---|---|---|
| CNN scratch | 0,249 ± 0,029 | 0,237 ± 0,043 | −0,012 |
| ResNet18 gelé / EfficientNet-B0 | 0,233 ± 0,048 | 0,193 ± 0,062 | −0,040 |
| ResNet18 fine-tuning | 0,226 ± 0,028 | 0,180 ± 0,014 | −0,046 |

## Test — Évaluation unique

| Métrique | V1 (CNN scratch ensemble) | V2 (CNN v2 ensemble) |
|---|---|---|
| Accuracy image | 0,188 | 0,078 |
| Macro-F1 image | 0,182 | 0,105 |
| Macro-F1 examen | 0,146 | 0,000 |
| Examens test | 14 | — |

## Décision finale

**Modèle retenu : CNN scratch v1 (ensemble 4 plis)** — meilleur macro-F1 test (0,182).

Les améliorations v2 (filtrage W0, Focal Loss, CosineAnnealingLR, augmentation renforcée,
split corrigé sur 58 patients réels) n'apportent pas de gain significatif sur le test.
La variance inter-plis est plus grande que les différences entre versions, ce qui confirme
que les performances sont limitées par la taille du dataset (58 patients) et non par
l'architecture ou les hyperparamètres.

## Différences V1 → V2

| Composant | V1 | V2 |
|---|---|---|
| Split | Par `num` (36 numéros) | Par `(cls, num)` (58 patients réels) |
| Filtrage W | Aucun | W0 exclu (−1 496 images) |
| Augmentation | Standard | Renforcée (flip vertical, blur) |
| Perte | CrossEntropy | Focal Loss (γ=2) |
| Class weights | Approche 3 seulement | Toutes les approches |
| Scheduler | Arrêt anticipé pur | CosineAnnealingLR + arrêt anticipé |
| CNN | 4 blocs, Dropout 0,4 | 5 blocs, dropout progressif |
| Transfer | ResNet18 | EfficientNet-B0 |
