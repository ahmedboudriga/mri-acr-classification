"""Découpage v2 — groupé par patient réel = (cls, num).

Correction v1 : en v1 le groupe était le numéro seul. Or 22 numéros
apparaissent dans plusieurs classes : ce sont des patients différents
qui partagent accidentellement le même numéro. Le vrai identifiant
patient est donc (cls, num), ce qui donne 58 patients au lieu de 36.

Entrée  : eda_local/patients_PRIVATE.csv  (produit par patients.py)
Sortie  : eda_local/split_v2_PRIVATE.csv  (colonnes split, fold)
"""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

df = pd.read_csv("eda_local/patients_PRIVATE.csv", keep_default_na=False)

# Identifiant patient corrigé
df["patient"] = df["cls"] + "_" + df["num"].astype(str)

target = df.cls.value_counts(normalize=True)


def folds(data, k, seed):
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return [data.index[v] for _, v in cv.split(data, data.cls, groups=data.patient)]


def gap(idx):
    p = df.loc[idx].cls.value_counts(normalize=True).reindex(target.index, fill_value=0)
    return float("inf") if (p == 0).any() else float((p - target).abs().sum())


best = None
for seed in range(200):
    for test in folds(df, 5, seed):
        rest = df.drop(test).reset_index()
        parts = [rest.loc[i, "index"].to_numpy() for i in folds(rest, 4, seed)]
        score = gap(test) + sum(gap(p) for p in parts) / 4
        if best is None or score < best[0]:
            best = (score, seed, test, parts)

score, seed, test, parts = best
assert score != float("inf"), "Impossible d'avoir les 4 classes partout"

df["fold"] = -1
for k, idx in enumerate(parts):
    df.loc[idx, "fold"] = k
df["split"] = df.fold.map(lambda f: "test" if f == -1 else "val" if f == 0 else "train")

# Vérification : aucun patient réel ne chevauche deux splits
assert df.groupby("patient").split.nunique().max() == 1, "Fuite entre ensembles"

df.to_csv("eda_local/split_v2_PRIVATE.csv", index=False)

order = ["train", "val", "test"]
print("Graine retenue :", seed)
print("\nImages :")
print(pd.crosstab(df.split, df.cls).reindex(order))
print("\nPatients réels (num,cls) par split :")
print(df.drop_duplicates(["patient", "cls"]).pipe(
    lambda d: pd.crosstab(d.split, d.cls)).reindex(order))
print("\nPatients uniques par split :", df.groupby("split").patient.nunique().reindex(order).to_dict())
print("Part des images (%) :", (df.split.value_counts(normalize=True) * 100).round(1).reindex(order).to_dict())
