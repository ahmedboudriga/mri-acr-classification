"""Phase A - exploration du dataset IRM mammaire (ACR2..ACR5).

Usage : python explore_dataset.py /chemin/dataset2 --out eda_local
Dépendances : numpy pandas pillow matplotlib (pydicom si fichiers DICOM).

report.json : statistiques agrégées, sans nom de fichier ni identifiant.
files_PRIVATE.csv et samples_PRIVATE.png : à garder en local, ne pas partager.
"""
import argparse, hashlib, json, re, sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

CLASSES = ["ACR2", "ACR3", "ACR4", "ACR5"]


def mask(name: str) -> str:
    """Remplace les lettres par A et les chiffres par 9 (anonymise le motif)."""
    return re.sub(r"\d", "9", re.sub(r"[^\W\d_]", "A", name))


def load(path: Path):
    """Retourne (tableau, mode, identifiant_patient_haché ou None)."""
    with path.open("rb") as f:
        header = f.read(132)
    if path.suffix.lower() in {".dcm", ".dicom"} or header[128:] == b"DICM":
        import pydicom
        ds = pydicom.dcmread(path)
        pid = str(ds.get("PatientID", "")).strip()
        hashed = hashlib.sha256(pid.encode()).hexdigest()[:12] if pid else None
        return ds.pixel_array, "DICOM", hashed
    with Image.open(path) as im:
        im.load()
        mode = im.mode
        if mode in ("P", "RGBA", "CMYK", "LA"):
            im = im.convert("RGB")
        return np.asarray(im), mode, None


def dhash(a: np.ndarray) -> str:
    """Empreinte perceptuelle : signale des candidats quasi-doublons."""
    g = a.astype(float)
    while g.ndim > 2:
        g = g.mean(axis=-1) if g.shape[-1] in (3, 4) else g[0]
    g = (g - g.min()) / (np.ptp(g) or 1) * 255
    s = np.asarray(Image.fromarray(g.astype(np.uint8)).resize((17, 16)), float)
    return np.packbits(s[:, 1:] > s[:, :-1]).tobytes().hex()


def scan(root: Path):
    rows, errors = [], []
    for cls in CLASSES:
        folder = root / cls
        if not folder.is_dir():
            sys.exit(f"Dossier manquant : {folder}")
        for p in sorted(folder.rglob("*")):
            if not p.is_file() or p.name.startswith(".") or p.name == "desktop.ini":
                continue
            rel = p.relative_to(folder)
            try:
                a, mode, pid = load(p)
                rows.append(dict(
                    path=str(p), cls=cls, ext=p.suffix.lower(), mode=mode,
                    shape="x".join(map(str, a.shape)), dtype=str(a.dtype),
                    mean=float(a.mean()), std=float(a.std()),
                    md5=hashlib.md5(f"{a.shape}{a.dtype}".encode() + a.tobytes()).hexdigest(),
                    dhash=dhash(a), patient_hash=pid,
                    depth=len(rel.parts) - 1, pattern=mask(rel.as_posix())))
            except Exception as e:  # fichier illisible : on le compte et on continue
                errors.append(dict(cls=cls, path=str(p), error=type(e).__name__))
    return pd.DataFrame(rows), errors


def groups(df, key):
    g = [x for _, x in df.groupby(key) if len(x) > 1]
    return dict(groups=len(g), files=sum(map(len, g)),
                cross_class_groups=sum(x.cls.nunique() > 1 for x in g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("eda_local"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df, errors = scan(args.root)
    if df.empty:
        sys.exit(f"Aucune image lisible. Erreurs : {Counter(e['error'] for e in errors)}")

    counts = df.cls.value_counts().reindex(CLASSES, fill_value=0)
    pid = df.patient_hash.dropna()
    report = dict(
        images_per_class=counts.to_dict(),
        total_readable=len(df),
        imbalance_ratio=round(float(counts.max() / counts.min()), 2) if counts.min() else None,
        unreadable=dict(Counter(f"{e['cls']}:{e['error']}" for e in errors)),
        extensions=df.ext.value_counts().to_dict(),
        modes=df["mode"].value_counts().to_dict(),
        dtypes=df.dtype.value_counts().to_dict(),
        top_shapes=df["shape"].value_counts().head(10).to_dict(),
        intensity_by_class=df.groupby("cls")[["mean", "std"]].mean().round(2).to_dict("index"),
        exact_duplicates=groups(df, "md5"),
        near_duplicate_candidates=groups(df, "dhash"),
        subfolder_depth={str(k): int(v) for k, v in df.depth.value_counts().items()},
        top_name_patterns=df.pattern.value_counts().head(15).to_dict(),
        dicom_images_with_patient_id=len(pid),
        dicom_unique_patients=int(pid.nunique()),
    )
    (args.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    df.to_csv(args.out / "files_PRIVATE.csv", index=False)
    if errors:
        pd.DataFrame(errors).to_csv(args.out / "errors_PRIVATE.csv", index=False)

    ax = counts.plot.bar(rot=0, title="Images lisibles par classe")
    ax.bar_label(ax.containers[0])
    plt.tight_layout()
    plt.savefig(args.out / "class_distribution.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for i, cls in enumerate(CLASSES):
        sub = df[df.cls == cls]
        sub = sub.sample(min(4, len(sub)), random_state=42)
        for ax in axes[i]:
            ax.axis("off")
        for ax, p in zip(axes[i], sub.path):
            a = load(Path(p))[0]
            while a.ndim > 2 and a.shape[-1] not in (3, 4):
                a = a[0]
            ax.imshow(a, cmap="gray")
            ax.set_title(cls)
    plt.tight_layout()
    plt.savefig(args.out / "samples_PRIVATE.png", dpi=120)
    plt.close()
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
