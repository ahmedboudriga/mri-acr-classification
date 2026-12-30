"""Génère notebooks/06_data_v2.ipynb"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(src):
    return {"cell_type": "code", "metadata": {}, "source": src,
            "outputs": [], "execution_count": None}


split_v2_src = (REPO / "src/data/split_v2.py").read_text()
prep_v2_src  = (REPO / "src/data/preprocessing_v2.py").read_text()

cells = [

# ── Titre ──────────────────────────────────────────────────────────────────
md("# 06. Données v2 — Correction du split et prétraitement amélioré\n\n"
   "**Corrections par rapport à v1 :**\n"
   "- Identifiant patient corrigé : `(cls, num)` au lieu de `num` seul → 58 patients réels\n"
   "- Filtrage des séquences W0 (avant injection, signal différent)\n"
   "- Augmentation renforcée : flip vertical, blur gaussien, affine élargie"),

# ── 1. Environnement ───────────────────────────────────────────────────────
md("## 1. Environnement et données"),

code(
    "from google.colab import drive\n"
    "import os, sys\n"
    "\n"
    "drive.mount('/content/drive')\n"
    "!unzip -oq \"/content/drive/MyDrive/projet_irm/projet_data.zip\" -d /content/projet\n"
    "\n"
    "# Vérifier la structure extraite\n"
    "print('=== Structure /content/projet/ ===')\n"
    "!ls /content/projet/\n"
    "print()\n"
    "print('=== Contenu eda_local/ ===')\n"
    "!ls /content/projet/eda_local/ 2>/dev/null || echo 'eda_local/ absent ou vide'\n"
    "print()\n"
    "print('=== dataset2/ présent ? ===')\n"
    "!ls /content/projet/dataset2/ 2>/dev/null | head -3 || echo 'ABSENT'"
),

code(
    "# Répertoire de travail = là où dataset2/ et eda_local/ sont présents\n"
    "# Chercher automatiquement le bon dossier\n"
    "import pathlib\n"
    "\n"
    "workdir = None\n"
    "for candidate in ['/content/projet', '/content/projet/data']:\n"
    "    if pathlib.Path(candidate, 'dataset2').exists():\n"
    "        workdir = candidate\n"
    "        break\n"
    "\n"
    "if workdir is None:\n"
    "    raise RuntimeError('dataset2/ introuvable. Vérifier le zip.')\n"
    "\n"
    "os.chdir(workdir)\n"
    "os.makedirs('eda_local', exist_ok=True)\n"
    "!mkdir -p /content/src/data\n"
    "sys.path.insert(0, '/content/src/data')\n"
    "print(f'Répertoire de travail : {workdir}')\n"
    "!ls"
),

# ── 2. Cloner le repo et écrire les scripts ───────────────────────────────
md("## 2. Récupération des scripts depuis GitHub"),

code(
    "if not os.path.exists('/content/repo'):\n"
    "    !git clone --quiet https://github.com/ahmedboudriga/mri-acr-classification.git /content/repo\n"
    "else:\n"
    "    !git -C /content/repo pull --quiet\n"
    "\n"
    "# Copier tous les scripts src/ utiles\n"
    "!cp /content/repo/src/data/patients.py      /content/src/data/patients.py\n"
    "print('Scripts copiés depuis le repo')"
),

md("## 3. Script split_v2.py"),
code("%%writefile /content/src/data/split_v2.py\n" + split_v2_src),

md("## 4. Script preprocessing_v2.py"),
code("%%writefile /content/src/data/preprocessing_v2.py\n" + prep_v2_src),

# ── 3. Génération ────────────────────────────────────────────────────────
md("## 5. Génération de patients_PRIVATE.csv puis split_v2_PRIVATE.csv"),

code(
    "# 1. patients_PRIVATE.csv (lu par split_v2.py)\n"
    "if not os.path.exists('eda_local/patients_PRIVATE.csv'):\n"
    "    print('Génération de patients_PRIVATE.csv...')\n"
    "    !python /content/src/data/patients.py\n"
    "else:\n"
    "    print('patients_PRIVATE.csv déjà présent')\n"
    "\n"
    "# Vérifier\n"
    "!ls eda_local/\n"
    "\n"
    "# 2. split_v2_PRIVATE.csv\n"
    "print('\\nGénération split v2 (200 graines × 5 plis ~ 1 min)...')\n"
    "!python /content/src/data/split_v2.py\n"
    "\n"
    "# Vérifier que le fichier existe\n"
    "assert os.path.exists('eda_local/split_v2_PRIVATE.csv'), 'ÉCHEC : split_v2_PRIVATE.csv non créé'\n"
    "print('split_v2_PRIVATE.csv créé avec succès')"
),

# ── 4. Comparaison ────────────────────────────────────────────────────────
md("## 6. Comparaison v1 vs v2"),

code(
    "import pandas as pd\n"
    "\n"
    "v1 = pd.read_csv('eda_local/split_PRIVATE.csv',    keep_default_na=False)\n"
    "v2 = pd.read_csv('eda_local/split_v2_PRIVATE.csv', keep_default_na=False)\n"
    "v2['patient'] = v2['cls'] + '_' + v2['num'].astype(str)\n"
    "\n"
    "print('=== V1 : groupé par num (36 numéros) ===')\n"
    "print('Numéros par split    :', v1.groupby('split').num.nunique().to_dict())\n"
    "print(pd.crosstab(v1.split, v1.cls).reindex(['train','val','test']))\n"
    "\n"
    "print()\n"
    "print('=== V2 : groupé par (cls,num) — 58 patients réels ===')\n"
    "print('Patients par split   :', v2.groupby('split').patient.nunique().to_dict())\n"
    "print(pd.crosstab(v2.split, v2.cls).reindex(['train','val','test']))\n"
    "\n"
    "print()\n"
    "assert v2.groupby('patient').split.nunique().max() == 1\n"
    "print('Anti-fuite OK — aucun patient dans deux splits')"
),

# ── 5. Filtrage W0 ────────────────────────────────────────────────────────
md("## 7. Effet du filtrage W0"),

code(
    "from preprocessing_v2 import filter_seqs\n"
    "\n"
    "print('Distribution des séquences W (v2) :')\n"
    "print(v2.seq.value_counts().sort_index())\n"
    "print()\n"
    "v2_f = filter_seqs(v2)\n"
    "print('\\nRépartition après filtrage W0 :')\n"
    "print(pd.crosstab(v2_f.split, v2_f.cls).reindex(['train','val','test']))"
),

# ── 6. Augmentation ───────────────────────────────────────────────────────
md("## 8. Vérification de l'augmentation v2"),

code(
    "import matplotlib\n"
    "matplotlib.use('Agg')\n"
    "import matplotlib.pyplot as plt\n"
    "from PIL import Image\n"
    "from preprocessing_v2 import build_transform_v2, compute_train_stats\n"
    "\n"
    "# data_root = là où dataset2/ se trouve\n"
    "data_root = os.getcwd()  # workdir contient déjà dataset2/\n"
    "stats = compute_train_stats(v2_f, data_root)\n"
    "print(f'Stats train v2 : mean={stats[0]:.4f}, std={stats[1]:.4f}')\n"
    "\n"
    "row = v2_f[v2_f.split == 'train'].iloc[100]\n"
    "img = Image.open(f\"{data_root}/{row.path}\")\n"
    "tfm = build_transform_v2('scratch', train=True, stats=stats)\n"
    "\n"
    "fig, axes = plt.subplots(1, 5, figsize=(15, 3))\n"
    "axes[0].imshow(img, cmap='gray')\n"
    "axes[0].set_title('Original')\n"
    "axes[0].axis('off')\n"
    "for i in range(1, 5):\n"
    "    t = tfm(img.copy()).squeeze().numpy()\n"
    "    axes[i].imshow(t, cmap='gray')\n"
    "    axes[i].set_title(f'Aug {i}')\n"
    "    axes[i].axis('off')\n"
    "fig.suptitle(f'Augmentation v2 — {row.cls}')\n"
    "fig.tight_layout()\n"
    "fig.savefig('/content/augmentation_v2_PRIVATE.png', dpi=120)\n"
    "from IPython.display import Image as IPImage, display\n"
    "display(IPImage('/content/augmentation_v2_PRIVATE.png'))"
),

# ── 7. Téléchargement ─────────────────────────────────────────────────────
md("## 9. Téléchargement des résultats privés\n\n"
   "| Fichier | Destination locale |\n"
   "|---|---|\n"
   "| `split_v2_PRIVATE.csv` | `data/eda_local/` |\n"
   "| `augmentation_v2_PRIVATE.png` | `resultats_prives/` |"),

code(
    "from google.colab import files\n"
    "import shutil\n"
    "\n"
    "# Copier split depuis workdir vers /content/ pour le téléchargement\n"
    "shutil.copy('eda_local/split_v2_PRIVATE.csv', '/content/split_v2_PRIVATE.csv')\n"
    "files.download('/content/split_v2_PRIVATE.csv')\n"
    "files.download('/content/augmentation_v2_PRIVATE.png')"
),

]

nb = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": []},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"}
    },
    "cells": cells
}

out = REPO / "notebooks/06_data_v2.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(f"Créé : {out}")
