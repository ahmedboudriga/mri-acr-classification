"""Évaluation v2 — ensemble des 4 CNN v2.

--mode verif : vérification sur la validation (sans toucher au test)
--mode test  : évaluation unique sur le test

Le test v1 (results/test_cnn_ensemble.json) reste intact.
Ce script écrit results/v2/test_cnn_v2_ensemble.json.
"""
import argparse, json, os, sys
from pathlib import Path

REPO    = Path(__file__).resolve().parents[2]
sys.path += [str(REPO / "src/data"), str(REPO / "src/models")]

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix
from torch.utils.data import DataLoader

from cnn_v2 import SmallCNNv2
from preprocessing_v2 import CLASSES, MRIDataset, build_transform_v2

LABELS  = list(range(len(CLASSES)))
# RUNS_V2 peut être surchargé via variable d'environnement (Kaggle)
RUNS_V2 = Path(os.environ.get("RUNS_V2", str(REPO / "runs/cv_v2")))


def macro_f1(y, pred):
    return f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)


def find_split_csv(root: Path) -> Path:
    # Variable d'environnement prioritaire (Kaggle)
    env = os.environ.get("SPLIT_CSV")
    if env and Path(env).exists():
        return Path(env)
    for p in [root / "data/eda_local/split_v2_PRIVATE.csv",
              root / "eda_local/split_v2_PRIVATE.csv"]:
        if p.exists():
            return p
    raise FileNotFoundError(f"split_v2_PRIVATE.csv introuvable sous {root}")


def find_data_root(root: Path) -> Path:
    for p in [root / "data", root]:
        if (p / "dataset2").exists():
            return p
    raise FileNotFoundError(f"dataset2/ introuvable sous {root}")


def predict(fold: int, df: pd.DataFrame, data_root: Path) -> np.ndarray:
    ck = torch.load(RUNS_V2 / f"cnn_v2_fold{fold}/best.pt",
                    map_location="cpu", weights_only=False)
    prep  = ck["config"]["preprocessing"]
    stats = (prep["mean"], prep["std"])
    model = SmallCNNv2()
    model.load_state_dict(ck["model"])
    model.eval()
    dataset = MRIDataset(df, data_root,
                         build_transform_v2("scratch", False, stats))
    with torch.no_grad():
        probs = [model(x).softmax(1)
                 for x, _, _ in DataLoader(dataset, batch_size=32, num_workers=2)]
    return torch.cat(probs).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["verif", "test"], required=True)
    ap.add_argument("--root", type=Path, default=REPO)
    args = ap.parse_args()

    split_csv = find_split_csv(args.root)
    data_root = find_data_root(args.root)
    df = pd.read_csv(split_csv, keep_default_na=False)

    # Filtrer W0 comme à l'entraînement
    from preprocessing_v2 import filter_seqs
    df = filter_seqs(df)

    if args.mode == "verif":
        scores = []
        for k in range(4):
            val = df[(df.split != "test") & (df.fold == k)].reset_index(drop=True)
            y   = val.cls.map(CLASSES.index).to_numpy()
            p   = predict(k, val, data_root)
            score = macro_f1(y, p.argmax(1))
            saved = json.loads((RUNS_V2 / f"cnn_v2_fold{k}/val_report.json").read_text())
            print(f"pli {k} : {len(val)} images | "
                  f"recalculé {score:.3f} | enregistré {saved['image_macro_f1']:.3f}")
            scores.append(score)
        print(f"Moyenne : {np.mean(scores):.3f} ± {np.std(scores):.3f}")
        return

    # ── Mode test ────────────────────────────────────────────────────────
    # Chemin de sortie : variable d'env OUT_JSON prioritaire, sinon results/v2/
    out = Path(os.environ.get("OUT_JSON",
               str(REPO / "results/v2/test_cnn_v2_ensemble.json")))
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        sys.exit(f"Le test v2 a déjà été évalué : {out}")

    test = df[df.split == "test"].reset_index(drop=True)
    p    = np.mean([predict(k, test, data_root) for k in range(4)], axis=0)
    y    = test.cls.map(CLASSES.index).to_numpy()
    pred = p.argmax(1)

    meta = test[["path", "cls", "num", "suffix"]].copy()
    meta[CLASSES] = p
    # Écrire les prédictions dans le dossier de sortie (pas REPO qui peut être read-only)
    out_dir = Path(os.environ.get("OUT_JSON", str(out))).parent
    pred_csv = out_dir / "test_v2_predictions_PRIVATE.csv"
    meta.to_csv(pred_csv, index=False)

    group = "patient" if "patient" in meta.columns else "num"
    exam  = meta.groupby(["cls", group, "suffix"])[CLASSES].mean()
    exam_y    = [CLASSES.index(c) for c in exam.index.get_level_values("cls")]
    exam_pred = exam.to_numpy().argmax(1)

    report = dict(
        images=len(test),
        image_accuracy=accuracy_score(y, pred),
        image_macro_f1=macro_f1(y, pred),
        image_level=classification_report(y, pred, labels=LABELS,
                                          target_names=CLASSES,
                                          output_dict=True, zero_division=0),
        confusion_matrix=confusion_matrix(y, pred, labels=LABELS).tolist(),
        exam_count=len(exam_y),
        exam_accuracy=accuracy_score(exam_y, exam_pred),
        exam_macro_f1=macro_f1(exam_y, exam_pred),
    )
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("image_level", "confusion_matrix")}, indent=2))


if __name__ == "__main__":
    main()
