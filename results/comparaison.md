# Validation croisée à 4 plis (test non évalué)
| Moyenne des plis | CNN | ResNet18 gelé | Fine-tuning + class weights |
|---|---|---|---|
| Macro-F1 image | 0.249 ± 0.029 | 0.233 ± 0.048 | 0.226 ± 0.028 |
| Macro-F1 examen | 0.237 ± 0.010 | 0.187 ± 0.093 | 0.205 ± 0.066 |
| Weighted-F1 | 0.277 | 0.263 | 0.265 |
| Accuracy image | 0.352 | 0.300 | 0.307 |

Macro-F1 sur prédictions cumulées : 0.327 / 0.251 / 0.236.

## Décision, fixée avant le test
- Critère : macro-F1 image moyen en validation croisée.
- Modèle retenu : CNN from scratch.
- Modèle final : moyenne des probabilités des 4 CNN (un par pli).
- Le test sera évalué une seule fois.
