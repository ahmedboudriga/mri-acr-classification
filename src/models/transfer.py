"""Approche 2 : ResNet18 préentraîné sur ImageNet, backbone gelé."""
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class FrozenResNet18(nn.Module):
    def __init__(self, n_classes: int = 4, pretrained: bool = True):
        super().__init__()
        self.net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.net.requires_grad_(False)
        self.net.fc = nn.Linear(self.net.fc.in_features, n_classes)  # seule partie entraînée

    def train(self, mode: bool = True):
        super().train(mode)
        self.net.eval()  # BatchNorm : on garde les statistiques ImageNet
        return self

    def forward(self, x):
        return self.net(x)
