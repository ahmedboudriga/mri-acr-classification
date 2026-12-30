"""Prétraitement v2.

Différences par rapport à v1 (preprocessing.py) :
1. Option de filtrage des séquences W (ex: exclure W0).
2. Augmentation renforcée : RandomVerticalFlip + GaussianBlur.
3. Utilise split_v2_PRIVATE.csv (groupé par patient réel).

kind="scratch"  : 1 canal, normalisé avec les statistiques du train.
kind="imagenet" : 3 canaux identiques, statistiques ImageNet.
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

CLASSES = ["ACR2", "ACR3", "ACR4", "ACR5"]
SIZE = 224
TEXT_ZONES = [(0.0, 0.94, 1.0, 1.0), (0.80, 0.90, 1.0, 1.0)]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Séquences à conserver (W0 = avant injection, signal différent → exclu par défaut)
DEFAULT_KEEP_SEQS = ["W1", "W2", "W3", "W4", "W5", "W6", "W7"]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def square_pad(img: Image.Image) -> Image.Image:
    img = img.convert("L")
    w, h = img.size
    for x0, y0, x1, y1 in TEXT_ZONES:
        img.paste(0, (round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))
    side = max(img.size)
    out = Image.new("L", (side, side), 0)
    out.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return out


def build_transform_v2(kind: str, train: bool = False, stats=None):
    """Transformations v2 avec augmentation renforcée."""
    if kind not in ("scratch", "imagenet"):
        raise ValueError(f"kind inconnu : {kind}")
    if kind == "scratch" and stats is None:
        raise ValueError("stats=(moyenne, écart-type) requis")

    steps = [T.Lambda(square_pad), T.Resize((SIZE, SIZE), antialias=True)]

    if train:
        steps += [
            T.RandomHorizontalFlip(0.5),
            T.RandomVerticalFlip(0.2),                            # nouveau v2
            T.RandomAffine(degrees=15, translate=(0.08, 0.08),
                           scale=(0.90, 1.10)),                    # élargi v2
            T.ColorJitter(brightness=0.15, contrast=0.15),        # élargi v2
            T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.3), # nouveau v2
        ]

    if kind == "imagenet":
        steps += [T.Grayscale(num_output_channels=3), T.ToTensor(),
                  T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    else:
        steps += [T.ToTensor(), T.Normalize([stats[0]], [stats[1]])]

    return T.Compose(steps)


def filter_seqs(df: pd.DataFrame, keep_seqs=None) -> pd.DataFrame:
    """Filtre les séquences W. Par défaut exclut W0."""
    if keep_seqs is None:
        keep_seqs = DEFAULT_KEEP_SEQS
    before = len(df)
    df = df[df.seq.isin(keep_seqs)].copy()
    print(f"Filtrage séquences {keep_seqs}: {before} → {len(df)} images "
          f"(−{before - len(df)} W0 exclues)")
    return df


def compute_train_stats(df: pd.DataFrame, root) -> tuple:
    """Moyenne et écart-type sur le train uniquement."""
    base = T.Compose([T.Lambda(square_pad),
                      T.Resize((SIZE, SIZE), antialias=True),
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


def make_loaders_v2(df, root, kind, stats=None, batch_size=32, workers=2, seed=42):
    loaders = {}
    for split in ("train", "val", "test"):
        train = split == "train"
        data = MRIDataset(df[df.split == split], root,
                          build_transform_v2(kind, train, stats))
        loaders[split] = DataLoader(
            data, batch_size=batch_size, shuffle=train, num_workers=workers,
            pin_memory=torch.cuda.is_available(), worker_init_fn=_seed_worker,
            generator=torch.Generator().manual_seed(seed))
    return loaders
