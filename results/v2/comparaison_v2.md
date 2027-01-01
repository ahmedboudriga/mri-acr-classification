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
| Examens test | 14 | 13 |

## Décision finale

**Modèle retenu : CNN from scratch V1 (ensemble des 4 plis)**, choisi sur le macro-F1 de
validation croisée (0,249), avant l'évaluation sur le test. La V2 est exploratoire : elle a
été conçue après observation du test V1, et son découpage par (classe, numéro) peut mélanger
des patientes si un numéro partagé désigne une même personne. La cause des faibles
performances n'est pas établie ; le petit nombre de patientes est une explication probable.

## Différences V1 → V2

| Composant | V1 | V2 |
|---|---|---|
| Split | Par `num` (36 numéros) | Par `(cls, num)` (58 couples) |
| Filtrage W | Aucun | W0 exclu (−1 496 images) |
| Augmentation | Standard | Renforcée (flip vertical, blur) |
| Perte | CrossEntropy | Focal Loss (γ=2) |
| Class weights | Approche 3 seulement | Toutes les approches |
| Scheduler | Arrêt anticipé pur | CosineAnnealingLR + arrêt anticipé |
| CNN | 4 blocs, Dropout 0,4 | 5 blocs, dropout progressif |
| Transfer | ResNet18 | EfficientNet-B0 |
