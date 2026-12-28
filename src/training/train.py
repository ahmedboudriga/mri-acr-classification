"""Entraînement : --model scratch (approche 1), resnet18 (approche 2)
ou resnet18_ft (approche 3).

 Le jeu de test n'est jamais évalué ici.

python train.py --root /chemin/projet --out /chemin/runs/cnn_v1
"""
import argparse, json, platform, sys, time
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

from cnn import SmallCNN
from preprocessing import (CLASSES, SIZE, TEXT_ZONES, compute_train_stats,
                           make_loaders, set_seed)
from transfer import FineTuneResNet18, FrozenResNet18

LABELS = list(range(len(CLASSES)))


def macro_f1(y, pred):
    return f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)


def run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None):
    """Une époque. Avec optimizer : entraînement, sinon évaluation."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", choices=["scratch", "resnet18", "resnet18_ft"], default="scratch")
    ap.add_argument("--no-pretrained", action="store_true", help="tests hors ligne")
    ap.add_argument("--fold", type=int, choices=[0, 1, 2, 3],
                    help="pli de validation croisée (le test reste exclu)")
    ap.add_argument("--lr-backbone", type=float, default=1e-5, help="resnet18_ft : layer4")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(args.root / "eda_local/split_PRIVATE.csv", keep_default_na=False)
    assert df.groupby("num").split.nunique().max() == 1, "Fuite entre ensembles"
    if args.fold is not None:
        dev = df.split != "test"
        df.loc[dev, "split"] = np.where(df.loc[dev, "fold"] == args.fold, "val", "train")
        assert df.groupby("num").split.nunique().max() == 1, "Fuite entre ensembles"
    stats = compute_train_stats(df, args.root)
    kind = "scratch" if args.model == "scratch" else "imagenet"
    loaders = make_loaders(df, args.root, kind, stats, args.batch_size, seed=args.seed)

    if args.model == "scratch":
        model, name = SmallCNN(), "SmallCNN"
    elif args.model == "resnet18_ft":
        model = FineTuneResNet18(pretrained=not args.no_pretrained)
        name = "ResNet18 (fine-tuning layer4 + class weights)"
    else:
        model = FrozenResNet18(pretrained=not args.no_pretrained)
        name = "ResNet18 (backbone gelé)"
    model = model.to(device)
    loss_fn = torch.nn.CrossEntropyLoss()  # validation : comparable entre approches
    train_loss_fn, class_weights = loss_fn, None
    if args.model == "resnet18_ft":
        counts = df[df.split == "train"].cls.value_counts().reindex(CLASSES)
        class_weights = (counts.sum() / (len(CLASSES) * counts)).tolist()
        train_loss_fn = torch.nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
        params = model.param_groups(args.lr, args.lr_backbone)
    else:
        params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr,
                                  weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    config = dict(
        model=name, class_weights=class_weights, parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        hyperparameters={k: v for k, v in vars(args).items() if k not in ("root", "out")},
        preprocessing=dict(kind=kind, size=SIZE, mean=stats[0], std=stats[1], text_zones=TEXT_ZONES),
        versions=dict(python=platform.python_version(), torch=torch.__version__,
                      torchvision=torchvision.__version__, sklearn=sklearn.__version__),
        device=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")
    (args.out / "config.json").write_text(json.dumps(config, indent=2))

    history, best, wait, start = [], -1.0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        t = time.time()
        tr_loss, tr_y, tr_p, _ = run_epoch(model, loaders["train"], train_loss_fn, device,
                                           optimizer, scaler)
        va_loss, va_y, va_p, _ = run_epoch(model, loaders["val"], loss_fn, device)
        row = dict(epoch=epoch,
                   train_loss=tr_loss, val_loss=va_loss,
                   train_acc=accuracy_score(tr_y, tr_p.argmax(1)),
                   val_acc=accuracy_score(va_y, va_p.argmax(1)),
                   val_macro_f1=macro_f1(va_y, va_p.argmax(1)),
                   seconds=time.time() - t)
        history.append(row)
        pd.DataFrame(history).to_csv(args.out / "history.csv", index=False)
        print(" | ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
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

    # Courbes
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in ((axes[0], "loss", "Loss"), (axes[1], "acc", "Accuracy")):
        ax.plot(h.epoch, h[f"train_{key}"], label="train")
        ax.plot(h.epoch, h[f"val_{key}"], label="validation")
        ax.set_title(title)
        ax.set_xlabel("époque")
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "curves.png", dpi=150)

    # Évaluation du meilleur modèle sur la VALIDATION
    model.load_state_dict(torch.load(args.out / "best.pt", map_location=device,
                                     weights_only=False)["model"])
    _, y, p, ids = run_epoch(model, loaders["val"], loss_fn, device)
    pred = p.argmax(1)
    meta = loaders["val"].dataset.df.iloc[ids][["path", "cls", "num", "suffix"]].copy()
    meta[CLASSES] = p
    meta.to_csv(args.out / "val_predictions_PRIVATE.csv", index=False)
    exam = meta.groupby(["cls", "num", "suffix"])[CLASSES].mean()
    exam_y = [CLASSES.index(c) for c in exam.index.get_level_values("cls")]
    exam_pred = exam.to_numpy().argmax(1)

    report = dict(
        best_epoch=best_epoch, training_minutes=(time.time() - start) / 60,
        image_level=classification_report(y, pred, labels=LABELS, target_names=CLASSES,
                                          output_dict=True, zero_division=0),
        image_accuracy=accuracy_score(y, pred), image_macro_f1=macro_f1(y, pred),
        confusion_matrix=confusion_matrix(y, pred, labels=LABELS).tolist(),
        exam_count=len(exam_y), exam_accuracy=accuracy_score(exam_y, exam_pred),
        exam_macro_f1=macro_f1(exam_y, exam_pred))
    (args.out / "val_report.json").write_text(json.dumps(report, indent=2))
    print(classification_report(y, pred, labels=LABELS, target_names=CLASSES,
                                zero_division=0))
    print("Matrice de confusion (lignes = vérité) :")
    print(np.array(report["confusion_matrix"]))
    print(f"Meilleure époque {best_epoch} | macro-F1 image {report['image_macro_f1']:.3f}"
          f" | macro-F1 examen {report['exam_macro_f1']:.3f} ({len(exam_y)} examens)")


if __name__ == "__main__":
    main()
