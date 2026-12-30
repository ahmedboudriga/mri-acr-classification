"""Ensemble des 4 CNN.

--mode verif : chaque CNN sur son pli de validation (le test n'est pas évalué).
--mode test  : évaluation unique de l'ensemble sur le test.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path += [str(REPO / "src/data"), str(REPO / "src/models")]

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from cnn import SmallCNN
from preprocessing import CLASSES, MRIDataset, build_transform

LABELS = list(range(len(CLASSES)))
ROOT = REPO / "data"
RUNS = REPO / "runs/cv"


def predict(fold, df):
    """Probabilités du CNN d'un pli, avec sa propre normalisation."""
    ck = torch.load(RUNS / f"scratch_fold{fold}/best.pt", map_location="cpu", weights_only=False)
    prep = ck["config"]["preprocessing"]
    model = SmallCNN()
    model.load_state_dict(ck["model"])
    model.eval()
    data = MRIDataset(df, ROOT, build_transform("scratch", False, (prep["mean"], prep["std"])))
    with torch.no_grad():
        probs = [model(x).softmax(1) for x, _, _ in DataLoader(data, batch_size=32, num_workers=2)]
    return torch.cat(probs).numpy()


def macro_f1(y, pred):
    return f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["verif", "test"], required=True)
    mode = ap.parse_args().mode
    df = pd.read_csv(ROOT / "eda_local/split_PRIVATE.csv", keep_default_na=False)

    if mode == "verif":
        scores = []
        for k in range(4):
            val = df[(df.split != "test") & (df.fold == k)].reset_index(drop=True)
            y = val.cls.map(CLASSES.index).to_numpy()
            score = macro_f1(y, predict(k, val).argmax(1))
            saved = json.loads((RUNS / f"scratch_fold{k}/val_report.json").read_text())
            print(f"pli {k} : {len(val)} images | recalculé {score:.3f} | "
                  f"enregistré {saved['image_macro_f1']:.3f}")
            scores.append(score)
        print(f"moyenne recalculée : {np.mean(scores):.3f} (attendu : 0.249)")
        return

    out = REPO / "results/test_cnn_ensemble.json"
    if out.exists():
        sys.exit("Le test a déjà été évalué : " + str(out))
    test = df[df.split == "test"].reset_index(drop=True)
    p = np.mean([predict(k, test) for k in range(4)], axis=0)
    y = test.cls.map(CLASSES.index).to_numpy()
    pred = p.argmax(1)

    meta = test[["path", "cls", "num", "suffix"]].copy()
    meta[CLASSES] = p
    meta.to_csv(REPO / "runs/test_predictions_PRIVATE.csv", index=False)
    exam = meta.groupby(["cls", "num", "suffix"])[CLASSES].mean()
    exam_y = [CLASSES.index(c) for c in exam.index.get_level_values("cls")]
    exam_pred = exam.to_numpy().argmax(1)

    report = dict(
        images=len(test), image_accuracy=accuracy_score(y, pred), image_macro_f1=macro_f1(y, pred),
        image_level=classification_report(y, pred, labels=LABELS, target_names=CLASSES,
                                          output_dict=True, zero_division=0),
        confusion_matrix=confusion_matrix(y, pred, labels=LABELS).tolist(),
        exam_count=len(exam_y), exam_accuracy=accuracy_score(exam_y, exam_pred),
        exam_macro_f1=macro_f1(exam_y, exam_pred))
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
