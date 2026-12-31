"""Entraînement v2.

Nouveautés par rapport à train.py :
- Utilise split_v2_PRIVATE.csv (patient = cls+num)
- Filtrage W0 activé par défaut
- Focal Loss disponible (--loss focal)
- Label smoothing disponible (--loss ce-smooth)
- CosineAnnealingLR au lieu d'arrêt anticipé pur
- Class weights sur toutes les approches (--class-weights)
- Modèles : scratch_v2, resnet18, resnet18_ft, efficientnet

Usage :
    python train_v2.py --root /chemin/projet --out /chemin/runs/cnn_v2_fold0
                       --model scratch_v2 --fold 0
"""
import argparse, json, os, platform, sys, time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path += [str(SRC / "data"), str(SRC / "models")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from cnn_v2 import SmallCNNv2
from cnn import SmallCNN
from preprocessing_v2 import (CLASSES, SIZE, TEXT_ZONES, compute_train_stats,
                               make_loaders_v2, set_seed, filter_seqs)
from transfer import FineTuneResNet18, FrozenResNet18

LABELS = list(range(len(CLASSES)))


# ── Focal Loss ────────────────────────────────────────────────────────────

class FocalLoss(torch.nn.Module):
    """Focal Loss — réduit le poids des exemples faciles."""

    def __init__(self, gamma: float = 2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, targets):
        ce = torch.nn.functional.cross_entropy(
            logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


# ── EfficientNet-B0 ───────────────────────────────────────────────────────

def make_efficientnet(pretrained: bool = True, n_classes: int = 4):
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    m = efficientnet_b0(weights=weights)
    m.requires_grad_(False)
    # Remplacer le classifier
    in_features = m.classifier[1].in_features
    m.classifier = torch.nn.Sequential(
        torch.nn.Dropout(0.4),
        torch.nn.Linear(in_features, n_classes),
    )
    return m


# ── Helpers ───────────────────────────────────────────────────────────────

def macro_f1(y, pred):
    return f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)


def get_class_weights(df, device):
    counts = df[df.split == "train"].cls.value_counts().reindex(CLASSES)
    w = counts.sum() / (len(CLASSES) * counts)
    return torch.tensor(w.tolist(), dtype=torch.float32, device=device)


def run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None):
    model.train(optimizer is not None)
    total, ys, probs, ids = 0.0, [], [], []
    amp = device.type == "cuda"
    for x, y, i in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            with torch.autocast(device.type, enabled=amp):
                logits = model(x)
                loss = loss_fn(logits, y)
        if optimizer is not None:
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total += loss.item() * len(y)
        ys.append(y.cpu())
        probs.append(logits.detach().float().softmax(1).cpu())
        ids.append(i)
    y = torch.cat(ys).numpy()
    p = torch.cat(probs).numpy()
    return total / len(y), y, p, torch.cat(ids).numpy()


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root",        type=Path, required=True)
    ap.add_argument("--out",         type=Path, required=True)
    ap.add_argument("--epochs",      type=int,   default=40)
    ap.add_argument("--patience",    type=int,   default=10)
    ap.add_argument("--batch-size",  type=int,   default=32)
    ap.add_argument("--lr",          type=float, default=1e-3)
    ap.add_argument("--weight-decay",type=float, default=1e-4)
    ap.add_argument("--seed",        type=int,   default=42)
    ap.add_argument("--model",
                    choices=["scratch_v2", "scratch", "resnet18",
                             "resnet18_ft", "efficientnet"],
                    default="scratch_v2")
    ap.add_argument("--loss",
                    choices=["ce", "ce-smooth", "focal"],
                    default="focal",
                    help="ce=CrossEntropy, ce-smooth=label smoothing 0.1, focal")
    ap.add_argument("--class-weights", action="store_true",
                    help="pondération inverse des fréquences de classe")
    ap.add_argument("--filter-w0",  action="store_true", default=True,
                    help="exclure les coupes W0 (défaut: True)")
    ap.add_argument("--no-filter-w0", dest="filter_w0", action="store_false")
    ap.add_argument("--fold",       type=int, choices=[0,1,2,3])
    ap.add_argument("--lr-backbone",type=float, default=1e-5)
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    # ── Données ──────────────────────────────────────────────────────────
    # Chercher le split : variable d'env prioritaire, puis root/data/eda_local/, puis root/eda_local/
    split_csv = None
    env_split = os.environ.get("SPLIT_CSV")
    if env_split and Path(env_split).exists():
        split_csv = Path(env_split)
    else:
        for candidate in [
            args.root / "data/eda_local/split_v2_PRIVATE.csv",
            args.root / "eda_local/split_v2_PRIVATE.csv",
        ]:
            if candidate.exists():
                split_csv = candidate
                break
        if split_csv is None:
            for candidate in [
                args.root / "data/eda_local/split_PRIVATE.csv",
                args.root / "eda_local/split_PRIVATE.csv",
            ]:
                if candidate.exists():
                    split_csv = candidate
                    print(f"[WARN] split_v2 absent, utilisation de {split_csv.name}")
                    break
    if split_csv is None:
        raise FileNotFoundError(
            f"Aucun fichier split trouvé sous {args.root}. "
            "Définir SPLIT_CSV ou placer split_v2_PRIVATE.csv dans eda_local/."
        )
    print(f"Split : {split_csv}")

    # Trouver le dossier contenant dataset2/
    for data_root in [args.root / "data", args.root]:
        if (data_root / "dataset2").exists():
            break
    else:
        raise FileNotFoundError(f"dataset2/ introuvable sous {args.root}")

    df = pd.read_csv(split_csv, keep_default_na=False)
    assert df.groupby("patient" if "patient" in df.columns else "num").split.nunique().max() == 1

    if args.fold is not None:
        dev = df.split != "test"
        df.loc[dev, "split"] = np.where(df.loc[dev, "fold"] == args.fold, "val", "train")

    if args.filter_w0:
        df = filter_seqs(df)

    kind = "scratch" if args.model in ("scratch_v2", "scratch") else "imagenet"
    stats = compute_train_stats(df, data_root)
    loaders = make_loaders_v2(df, data_root, kind, stats,
                               args.batch_size, seed=args.seed)

    # ── Modèle ───────────────────────────────────────────────────────────
    if args.model == "scratch_v2":
        model, name = SmallCNNv2(), "SmallCNNv2"
    elif args.model == "scratch":
        model, name = SmallCNN(), "SmallCNN (v1)"
    elif args.model == "resnet18_ft":
        model = FineTuneResNet18(pretrained=not args.no_pretrained)
        name = "ResNet18 fine-tuning"
    elif args.model == "efficientnet":
        model = make_efficientnet(pretrained=not args.no_pretrained)
        name = "EfficientNet-B0"
    else:
        model = FrozenResNet18(pretrained=not args.no_pretrained)
        name = "ResNet18 gelé"
    model = model.to(device)

    # ── Poids de classe ──────────────────────────────────────────────────
    cw = get_class_weights(df, device) if args.class_weights else None

    # ── Fonction de perte ────────────────────────────────────────────────
    if args.loss == "focal":
        train_loss_fn = FocalLoss(gamma=2.0, weight=cw)
    elif args.loss == "ce-smooth":
        train_loss_fn = torch.nn.CrossEntropyLoss(
            weight=cw, label_smoothing=0.1)
    else:
        train_loss_fn = torch.nn.CrossEntropyLoss(weight=cw)
    # Validation toujours en CE sans smoothing pour comparaison équitable
    val_loss_fn = torch.nn.CrossEntropyLoss()

    # ── Optimiseur ───────────────────────────────────────────────────────
    if args.model == "resnet18_ft":
        params = model.param_groups(args.lr, args.lr_backbone)
    elif args.model == "efficientnet":
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr,
                                  weight_decay=args.weight_decay)

    # CosineAnnealingLR : descend le lr jusqu'à lr/100 sur toute la durée
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr / 100)

    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    # ── Config ───────────────────────────────────────────────────────────
    config = dict(
        model=name,
        class_weights=cw.tolist() if cw is not None else None,
        parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters()
                                 if p.requires_grad),
        hyperparameters={k: v for k, v in vars(args).items()
                         if k not in ("root", "out")},
        preprocessing=dict(kind=kind, size=SIZE, mean=stats[0], std=stats[1],
                           text_zones=TEXT_ZONES, filter_w0=args.filter_w0),
        versions=dict(python=platform.python_version(),
                      torch=torch.__version__,
                      torchvision=torchvision.__version__,
                      sklearn=sklearn.__version__),
        device=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    )
    (args.out / "config.json").write_text(json.dumps(config, indent=2))

    # ── Entraînement ─────────────────────────────────────────────────────
    history, best, wait, start = [], -1.0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        t = time.time()
        tr_loss, tr_y, tr_p, _ = run_epoch(
            model, loaders["train"], train_loss_fn, device, optimizer, scaler)
        va_loss, va_y, va_p, _ = run_epoch(
            model, loaders["val"], val_loss_fn, device)
        scheduler.step()

        row = dict(
            epoch=epoch,
            lr=optimizer.param_groups[0]["lr"],
            train_loss=tr_loss, val_loss=va_loss,
            train_acc=accuracy_score(tr_y, tr_p.argmax(1)),
            val_acc=accuracy_score(va_y, va_p.argmax(1)),
            val_macro_f1=macro_f1(va_y, va_p.argmax(1)),
            seconds=time.time() - t,
        )
        history.append(row)
        pd.DataFrame(history).to_csv(args.out / "history.csv", index=False)
        print(" | ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in row.items()), flush=True)

        if row["val_macro_f1"] > best:
            best, wait, best_epoch = row["val_macro_f1"], 0, epoch
            torch.save(dict(model=model.state_dict(), epoch=epoch, config=config),
                       args.out / "best.pt")
        else:
            wait += 1
            if wait >= args.patience:
                print("Early stopping")
                break

    # ── Courbes ──────────────────────────────────────────────────────────
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key, title in [
        (axes[0], "loss", "Loss"),
        (axes[1], "acc",  "Accuracy"),
        (axes[2], "val_macro_f1", "Macro-F1 val"),
    ]:
        if key == "val_macro_f1":
            ax.plot(h.epoch, h.val_macro_f1, label="val macro-F1")
        else:
            ax.plot(h.epoch, h[f"train_{key}"], label="train")
            ax.plot(h.epoch, h[f"val_{key}"],   label="val")
        ax.set_title(title)
        ax.set_xlabel("époque")
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "curves.png", dpi=150)

    # ── Évaluation finale sur la validation ──────────────────────────────
    model.load_state_dict(
        torch.load(args.out / "best.pt", map_location=device,
                   weights_only=False)["model"])
    _, y, p, ids = run_epoch(model, loaders["val"], val_loss_fn, device)
    pred = p.argmax(1)

    meta = loaders["val"].dataset.df.iloc[ids][["path", "cls", "num", "suffix"]].copy()
    meta[CLASSES] = p
    meta.to_csv(args.out / "val_predictions_PRIVATE.csv", index=False)

    group_col = "patient" if "patient" in meta.columns else "num"
    exam = meta.groupby(["cls", group_col, "suffix"])[CLASSES].mean()
    exam_y    = [CLASSES.index(c) for c in exam.index.get_level_values("cls")]
    exam_pred = exam.to_numpy().argmax(1)

    report = dict(
        best_epoch=best_epoch,
        training_minutes=(time.time() - start) / 60,
        image_level=classification_report(
            y, pred, labels=LABELS, target_names=CLASSES,
            output_dict=True, zero_division=0),
        image_accuracy=accuracy_score(y, pred),
        image_macro_f1=macro_f1(y, pred),
        confusion_matrix=confusion_matrix(y, pred, labels=LABELS).tolist(),
        exam_count=len(exam_y),
        exam_accuracy=accuracy_score(exam_y, exam_pred),
        exam_macro_f1=macro_f1(exam_y, exam_pred),
    )
    (args.out / "val_report.json").write_text(json.dumps(report, indent=2))

    print(classification_report(y, pred, labels=LABELS,
                                target_names=CLASSES, zero_division=0))
    print("Matrice de confusion :")
    print(np.array(report["confusion_matrix"]))
    print(f"Meilleure époque {best_epoch} | "
          f"macro-F1 image {report['image_macro_f1']:.3f} | "
          f"macro-F1 examen {report['exam_macro_f1']:.3f} "
          f"({report['exam_count']} examens)")


if __name__ == "__main__":
    main()
