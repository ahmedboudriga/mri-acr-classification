"""Grad-CAM sur les 4 CNN scratch (un checkpoint par pli).

Pour chaque classe ACR, on sélectionne une image de validation,
on calcule la carte Grad-CAM et on sauvegarde une figure côte à côte
(image originale | heatmap superposée) dans results/gradcam/.

Aucune image n'est publiée : les sorties restent dans le dépôt local.

Usage :
    python src/evaluation/gradcam.py --root /chemin/projet
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path += [str(REPO / "src/data"), str(REPO / "src/models")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from cnn import SmallCNN
from preprocessing import CLASSES, build_transform

RUNS = REPO / "runs/cv"


# ---------------------------------------------------------------------------
# Grad-CAM générique
# ---------------------------------------------------------------------------

class GradCAM:
    """Grad-CAM pour un module cible (dernière couche convolutive)."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.activation = None
        self.gradient = None
        self._hooks = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _, __, output):
        self.activation = output.detach()

    def _save_gradient(self, _, __, grad_output):
        self.gradient = grad_output[0].detach()

    def __call__(self, x: torch.Tensor, class_idx: int = None) -> np.ndarray:
        """Retourne la carte Grad-CAM normalisée [0,1] de taille (H, W)."""
        self.model.zero_grad()
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(1).item()
        logits[0, class_idx].backward()

        # Poids = moyenne spatiale des gradients par canal
        weights = self.gradient.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)
        cam = (weights * self.activation).sum(dim=1).squeeze(0)  # (H, W)
        cam = F.relu(cam)
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam.cpu().numpy()

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def load_cnn(fold: int, device: torch.device):
    ck = torch.load(RUNS / f"scratch_fold{fold}/best.pt",
                    map_location=device, weights_only=False)
    model = SmallCNN()
    model.load_state_dict(ck["model"])
    model.eval().to(device)
    prep = ck["config"]["preprocessing"]
    stats = (prep["mean"], prep["std"])
    return model, stats


def preprocess(path: Path, stats: tuple, device: torch.device) -> torch.Tensor:
    tfm = build_transform("scratch", train=False, stats=stats)
    with Image.open(path) as img:
        x = tfm(img)
    return x.unsqueeze(0).to(device)


def pick_images(df: pd.DataFrame, root: Path, split: str = "val") -> dict:
    """Un chemin par classe dans le split donné, coupe W3 préférée."""
    chosen = {}
    for cls in CLASSES:
        sub = df[(df.split == split) & (df.cls == cls) & (df.seq == "W3")]
        if sub.empty:
            sub = df[(df.split == split) & (df.cls == cls)]
        row = sub.iloc[len(sub) // 2]
        chosen[cls] = root / row.path
    return chosen


def overlay(image_gray: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Superpose la heatmap (jet) sur l'image en niveaux de gris."""
    h, w = image_gray.shape
    cam_resized = np.array(
        Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    ) / 255.0
    rgb = np.stack([image_gray] * 3, axis=-1)          # (H, W, 3)  gris → RGB
    heatmap = plt.cm.jet(cam_resized)[..., :3]          # (H, W, 3)  jet colormap
    blended = 0.55 * rgb + 0.45 * heatmap
    return np.clip(blended, 0, 1)


# ---------------------------------------------------------------------------
# Figure principale : grille (classe × pli)
# ---------------------------------------------------------------------------

def make_figure(images: dict, root: Path, device: torch.device, out_dir: Path):
    """Génère results/gradcam/gradcam_grid.png : 4 classes × 4 plis."""
    n_classes = len(CLASSES)
    n_folds = 4
    fig, axes = plt.subplots(
        n_classes, n_folds * 2,
        figsize=(n_folds * 2 * 2.8, n_classes * 3),
    )

    for col_fold in range(n_folds):
        model, stats = load_cnn(col_fold, device)
        # Dernière couche conv = features.3.0 (Conv2d dans le 4e bloc)
        target_layer = model.features[3][0]
        gcam = GradCAM(model, target_layer)

        for row_cls, cls in enumerate(CLASSES):
            img_path = images[cls]
            x = preprocess(img_path, stats, device)

            # Image originale (niveaux de gris, dénormalisée)
            img_np = x.squeeze().cpu().numpy()
            img_np = img_np * stats[1] + stats[0]          # dénormaliser
            img_np = np.clip(img_np, 0, 1)

            # Grad-CAM sur la classe vraie
            true_idx = CLASSES.index(cls)
            cam = gcam(x.clone().requires_grad_(True), class_idx=true_idx)

            ax_orig = axes[row_cls, col_fold * 2]
            ax_cam  = axes[row_cls, col_fold * 2 + 1]

            ax_orig.imshow(img_np, cmap="gray", vmin=0, vmax=1)
            ax_orig.axis("off")
            if row_cls == 0:
                ax_orig.set_title(f"Pli {col_fold}\noriginal", fontsize=8)

            ax_cam.imshow(overlay(img_np, cam))
            ax_cam.axis("off")
            if row_cls == 0:
                ax_cam.set_title(f"Pli {col_fold}\nGrad-CAM", fontsize=8)
            if col_fold == 0:
                ax_orig.set_ylabel(cls, fontsize=9, rotation=0, labelpad=40,
                                   va="center")

        gcam.remove_hooks()

    fig.suptitle(
        "Grad-CAM — CNN scratch — classe vraie (validation)\n"
        "Chaque paire colonnes : image originale | activation",
        fontsize=10, y=1.01,
    )
    fig.tight_layout()
    out_path = out_dir / "gradcam_grid.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Sauvegardé : {out_path}")


# ---------------------------------------------------------------------------
# Figure secondaire : classe prédite vs classe vraie (fold 0 uniquement)
# ---------------------------------------------------------------------------

def make_pred_vs_true(images: dict, root: Path, device: torch.device, out_dir: Path):
    """Pour chaque classe, montre Grad-CAM sur la classe vraie ET la classe prédite."""
    model, stats = load_cnn(0, device)
    target_layer = model.features[3][0]
    gcam = GradCAM(model, target_layer)

    fig, axes = plt.subplots(len(CLASSES), 3, figsize=(9, len(CLASSES) * 3))
    for row_cls, cls in enumerate(CLASSES):
        img_path = images[cls]
        x = preprocess(img_path, stats, device)
        img_np = x.squeeze().cpu().numpy() * stats[1] + stats[0]
        img_np = np.clip(img_np, 0, 1)

        # Prédiction
        with torch.no_grad():
            logits = model(x)
        pred_idx = logits.argmax(1).item()
        pred_cls = CLASSES[pred_idx]
        true_idx = CLASSES.index(cls)

        cam_true = gcam(x.clone().requires_grad_(True), class_idx=true_idx)
        cam_pred = gcam(x.clone().requires_grad_(True), class_idx=pred_idx)

        axes[row_cls, 0].imshow(img_np, cmap="gray", vmin=0, vmax=1)
        axes[row_cls, 0].axis("off")
        axes[row_cls, 0].set_ylabel(f"Vrai : {cls}", fontsize=9,
                                    rotation=0, labelpad=55, va="center")
        axes[row_cls, 1].imshow(overlay(img_np, cam_true))
        axes[row_cls, 1].axis("off")
        axes[row_cls, 1].set_title(f"Grad-CAM({cls})" if row_cls == 0 else "")
        axes[row_cls, 2].imshow(overlay(img_np, cam_pred))
        axes[row_cls, 2].axis("off")
        title = f"Grad-CAM(prédit={pred_cls})"
        correct = "✓" if pred_cls == cls else "✗"
        axes[row_cls, 2].set_title(
            f"{title} {correct}" if row_cls == 0 else f"prédit={pred_cls} {correct}",
            fontsize=8,
        )

    if axes.ndim == 2:
        axes[0, 0].set_title("Original", fontsize=9)
        axes[0, 1].set_title("Grad-CAM classe vraie", fontsize=9)

    gcam.remove_hooks()
    fig.suptitle("Grad-CAM pli 0 — classe vraie vs classe prédite", fontsize=10, y=1.01)
    fig.tight_layout()
    out_path = out_dir / "gradcam_pred_vs_true.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Sauvegardé : {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=REPO)
    ap.add_argument("--split", choices=["val", "train"], default="val",
                    help="ensemble dans lequel piocher les images exemples")
    args = ap.parse_args()

    out_dir = args.root / "results/gradcam"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    df = pd.read_csv(args.root / "data/eda_local/split_PRIVATE.csv",
                     keep_default_na=False)
    images = pick_images(df, args.root / "data", split=args.split)
    for cls, p in images.items():
        print(f"  {cls} → {p.relative_to(args.root)}")

    print("Génération de la grille (4 classes × 4 plis)…")
    make_figure(images, args.root / "data", device, out_dir)

    print("Génération vraie vs prédite (pli 0)…")
    make_pred_vs_true(images, args.root / "data", device, out_dir)

    print("Terminé.")


if __name__ == "__main__":
    main()
