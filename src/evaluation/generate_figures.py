"""Génère les figures du rapport depuis les JSON de résultats.

Sorties dans results/figures/ :
- comparaison_v1_v2.png  : barres macro-F1 val par modèle
- confusion_matrix_v1.png : matrice de confusion test v1
- confusion_matrix_v2.png : matrice de confusion test v2 (si disponible)
- learning_curves_v1.png  : courbes loss/acc des 4 plis v1
- learning_curves_v2.png  : courbes loss/acc des 4 plis v2

Usage : python src/evaluation/generate_figures.py --root .
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASSES = ["ACR2", "ACR3", "ACR4", "ACR5"]


def load_json(path):
    return json.loads(Path(path).read_text())


# ── Comparaison v1 vs v2 ──────────────────────────────────────────────────

def fig_comparaison(out_dir: Path):
    models = ["CNN scratch", "ResNet18 gelé", "ResNet18 ft"]
    v1 = [0.249, 0.233, 0.226]
    v1_std = [0.029, 0.048, 0.028]
    v2 = [0.237, 0.193, 0.180]
    v2_std = [0.043, 0.062, 0.014]

    x = np.arange(len(models))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - w/2, v1, w, yerr=v1_std, label="V1", color="#4C72B0",
                   capsize=4, error_kw={"linewidth": 1.2})
    bars2 = ax.bar(x + w/2, v2, w, yerr=v2_std, label="V2", color="#DD8452",
                   capsize=4, error_kw={"linewidth": 1.2})
    ax.set_ylabel("Macro-F1 (validation croisée)")
    ax.set_title("Comparaison macro-F1 validation — V1 vs V2")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 0.45)
    ax.legend()
    ax.axhline(0.25, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    # Valeurs sur les barres
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    out = out_dir / "comparaison_v1_v2.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Sauvegardé : {out}")


# ── Matrices de confusion ─────────────────────────────────────────────────

def fig_confusion(cm, title, out_path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)
    ax.set(xticks=range(4), yticks=range(4),
           xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Prédit", ylabel="Vérité", title=title)
    thresh = cm.max() / 2
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Sauvegardé : {out_path}")


# ── Courbes d'apprentissage ───────────────────────────────────────────────

def fig_learning_curves(runs_dir: Path, label: str, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    any_found = False

    for fold in range(4):
        h_path = runs_dir / f"scratch_fold{fold}/history.csv" if "cv" == runs_dir.name \
                 else runs_dir / f"cnn_v2_fold{fold}/history.csv"
        # Chercher dans les deux noms possibles
        for candidate in [
            runs_dir / f"scratch_fold{fold}/history.csv",
            runs_dir / f"cnn_v2_fold{fold}/history.csv",
        ]:
            if candidate.exists():
                h_path = candidate
                break
        else:
            continue

        h = pd.read_csv(h_path)
        any_found = True
        c = colors[fold]
        axes[0].plot(h.epoch, h.train_loss, color=c, linestyle="--", alpha=0.5)
        axes[0].plot(h.epoch, h.val_loss,   color=c, label=f"Pli {fold}")
        axes[1].plot(h.epoch, h.train_acc,  color=c, linestyle="--", alpha=0.5)
        axes[1].plot(h.epoch, h.val_acc,    color=c, label=f"Pli {fold}")

    if not any_found:
        print(f"[WARN] Aucun history.csv trouvé dans {runs_dir}")
        plt.close(fig)
        return

    axes[0].set_title(f"Loss — {label}")
    axes[0].set_xlabel("Époque")
    axes[0].legend(fontsize=8)
    axes[1].set_title(f"Accuracy — {label}")
    axes[1].set_xlabel("Époque")
    axes[1].legend(fontsize=8)
    fig.text(0.5, 0.01, "Trait plein = val, pointillé = train",
             ha="center", fontsize=8, color="gray")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Sauvegardé : {out_path}")


# ── Comparaison par classe ────────────────────────────────────────────────

def fig_per_class(report_v1, report_v2, out_path):
    metrics = ["precision", "recall", "f1-score"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    x = np.arange(len(CLASSES))
    w = 0.35

    for ax, m in zip(axes, metrics):
        v1_vals = [report_v1["image_level"][c][m] for c in CLASSES]
        v2_vals = [report_v2["image_level"][c][m] for c in CLASSES] \
                  if report_v2 else [0] * 4
        ax.bar(x - w/2, v1_vals, w, label="V1", color="#4C72B0")
        if report_v2:
            ax.bar(x + w/2, v2_vals, w, label="V2", color="#DD8452")
        ax.set_title(m.capitalize())
        ax.set_xticks(x)
        ax.set_xticklabels(CLASSES)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)

    fig.suptitle("Métriques par classe — Test (V1 vs V2)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Sauvegardé : {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    args = ap.parse_args()

    out_dir = args.root / "results/figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Comparaison v1 vs v2
    fig_comparaison(out_dir)

    # Matrice confusion v1
    r_test_v1 = load_json(args.root / "results/test_cnn_ensemble.json")
    fig_confusion(r_test_v1["confusion_matrix"],
                  "Matrice de confusion — Test V1 (CNN scratch ensemble)",
                  out_dir / "confusion_matrix_v1.png")

    # Matrice confusion v2 si disponible
    r_test_v2_path = args.root / "results/v2/test_cnn_v2_ensemble.json"
    r_test_v2 = None
    if r_test_v2_path.exists():
        r_test_v2 = load_json(r_test_v2_path)
        fig_confusion(r_test_v2["confusion_matrix"],
                      "Matrice de confusion — Test V2 (CNN v2 ensemble)",
                      out_dir / "confusion_matrix_v2.png")

    # Courbes d'apprentissage v1
    fig_learning_curves(
        args.root / "runs/cv",
        "V1 — CNN scratch",
        out_dir / "learning_curves_v1.png"
    )

    # Courbes d'apprentissage v2
    fig_learning_curves(
        args.root / "runs/cv_v2",
        "V2 — CNN scratch v2",
        out_dir / "learning_curves_v2.png"
    )

    # Métriques par classe
    fig_per_class(r_test_v1, r_test_v2, out_dir / "metrics_per_class.png")

    print(f"\nToutes les figures sont dans {out_dir}")


if __name__ == "__main__":
    main()
