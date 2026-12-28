"""Prétraitement commun à l'entraînement, à l'évaluation et à l'application.

kind="scratch"  : 1 canal, normalisé avec les statistiques du train.
kind="imagenet" : 3 canaux identiques, statistiques ImageNet.
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

CLASSES = ["ACR2", "ACR3", "ACR4", "ACR5"]
SIZE = 224
# Zones du texte incrusté, en fractions (x0, y0, x1, y1) de l'image d'origine
TEXT_ZONES = [(0.0, 0.94, 1.0, 1.0),   # ligne du bas, toute la largeur
              (0.80, 0.90, 1.0, 1.0)]  # coin bas droit (texte sur deux lignes)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def square_pad(img: Image.Image) -> Image.Image:
    """Niveaux de gris, masque le bas (texte) puis complète en carré noir."""
    img = img.convert("L")  # copie : l'image d'origine reste intacte
    w, h = img.size
    for x0, y0, x1, y1 in TEXT_ZONES:
        img.paste(0, (round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))
    side = max(img.size)
    out = Image.new("L", (side, side), 0)
    out.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return out


def build_transform(kind: str, train: bool = False, stats=None):
    if kind not in ("scratch", "imagenet"):
        raise ValueError(f"kind inconnu : {kind}")
    if kind == "scratch" and stats is None:
        raise ValueError("stats=(moyenne, écart-type) du train requis")
    steps = [T.Lambda(square_pad), T.Resize((SIZE, SIZE), antialias=True)]
    if train:
        steps += [
            T.RandomHorizontalFlip(0.5),
            T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            T.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    if kind == "imagenet":
        steps += [T.Grayscale(num_output_channels=3), T.ToTensor(),
                  T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    else:
        steps += [T.ToTensor(), T.Normalize([stats[0]], [stats[1]])]
    return T.Compose(steps)


def compute_train_stats(df: pd.DataFrame, root) -> tuple:
    """Moyenne et écart-type des pixels [0, 1], sur le train uniquement."""
    base = T.Compose([T.Lambda(square_pad), T.Resize((SIZE, SIZE), antialias=True),
                      T.ToTensor()])
    total = total_sq = count = 0.0
    for path in df.loc[df.split == "train", "path"]:
        with Image.open(Path(root) / path) as img:
            x = base(img).double()
        total += x.sum().item()
        total_sq += (x ** 2).sum().item()
        count += x.numel()
    if count == 0:
        raise ValueError("Aucune image d'entraînement")
    mean = total / count
    return mean, float(np.sqrt(total_sq / count - mean ** 2))


class MRIDataset(Dataset):
    """Retourne (image, classe, position dans le tableau)."""

    def __init__(self, df: pd.DataFrame, root, transform):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(self.root / row.path) as img:
            x = self.transform(img)
        return x, CLASSES.index(row.cls), i


def _seed_worker(_):
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


def make_loaders(df, root, kind, stats=None, batch_size=32, workers=2, seed=42):
    loaders = {}
    for split in ("train", "val", "test"):
        train = split == "train"
        data = MRIDataset(df[df.split == split], root,
                          build_transform(kind, train, stats))
        loaders[split] = DataLoader(
            data, batch_size=batch_size, shuffle=train, num_workers=workers,
            pin_memory=torch.cuda.is_available(), worker_init_fn=_seed_worker,
            generator=torch.Generator().manual_seed(seed))
    return loaders
