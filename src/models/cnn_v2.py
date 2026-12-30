"""Approche 1 v2 : CNN from scratch amélioré.

Différences par rapport à v1 (cnn.py) :
- 5 blocs au lieu de 4 (plus de capacité)
- Dropout progressif (0.25 dans les couches intermédiaires, 0.5 en tête)
- BatchNorm maintenu
"""
import torch.nn as nn


def block(c_in: int, c_out: int, dropout: float = 0.0) -> nn.Sequential:
    layers = [
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    ]
    if dropout > 0:
        layers.append(nn.Dropout2d(dropout))
    return nn.Sequential(*layers)


class SmallCNNv2(nn.Module):
    """CNN 5 blocs avec dropout progressif. Entrée : 1×224×224."""

    def __init__(self, n_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(
            block(1,   32),
            block(32,  64),
            block(64,  128, dropout=0.1),
            block(128, 256, dropout=0.2),
            block(256, 256, dropout=0.25),   # bloc supplémentaire v2
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
