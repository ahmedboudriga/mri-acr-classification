"""Génère notebooks/06_data_v2.ipynb — aucun git clone, tout en autosuffisant."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(src):
    return {"cell_type": "code", "metadata": {}, "source": src,
            "outputs": [], "execution_count": None}


patients_src  = (REPO / "src/data/patients.py").read_text()
split_v2_src  = (REPO / "src/data/split_v2.py").read_text()
prep_v2_src   = (REPO / "src/data/preprocessing_v2.py").read_text()

cells = [

md("# 06. Données v2 — Correction du split et prétraitement amélioré\n\n"
   "**Corrections par rapport à v1 :**\n"
   "- Identifiant patient corrigé : `(cls, num)` au lieu de `num` seul → 58 patients réels\n"
   "- Filtrage des séquences W0 (avant injection, signal différent)\n"
   "- Augmentation renforcée : flip vertical, blur gaussien, affine élargie\n\n"
   "> Notebook autosuffisant — aucun clone Git requis."),

# ── 1. Environnement ───────────────────────────────────────────────────────
md("## 1. Environnement et données"),

code(
    "from google.colab import drive\n"
    "import os, sys, pathlib\n"
    "\n"
    "drive.mount('/content/drive')\n"
    "!unzip -oq \"/content/drive/MyDrive/projet_irm/projet_data.zip\" -d /content/projet\n"
    "\n"
    "print('=== Structure /content/projet/ ===')\n"
    "!ls /content/projet/\n"
    "print()\n"
    "print('=== eda_local/ ===')\n"
    "!ls /content/projet/eda_local/ 2>/dev/null || echo 'vide ou absent'"
),

code(
    "# Détecter automatiquement le dossier contenant dataset2/\n"
    "workdir = None\n"
    "for candidate in ['/content/projet', '/content/projet/data']:\n"
    "    if pathlib.Path(candidate, 'dataset2').exists():\n"
    "        workdir = candidate\n"
    "        break\n"
    "if workdir is None:\n"
    "    raise RuntimeError('dataset2/ introuvable — vérifier le zip')\n"
    "\n"
    "os.chdir(workdir)\n"
    "os.makedirs('eda_local', exist_ok=True)\n"
    "os.makedirs('/content/src/data', exist_ok=True)\n"
    "sys.path.insert(0, '/content/src/data')\n"
    "print('workdir :', workdir)\n"
    "!ls"
),

# ── 2. Écriture de tous les scripts ───────────────────────────────────────
md("## 2. Écriture des scripts (autosuffisant — pas de clone Git)"),

code("%%writefile /content/src/data/patients.py\n" + patients_src),
code("%%writefile /content/src/data/split_v2.py\n"  + split_v2_src),
code("%%writefile /content/src/data/preprocessing_v2.py\n" + prep_v2_src),

# ── 3. Génération ────────────────────────────────────────────────────────
md("## 3. Génération de patients_PRIVATE.csv puis split_v2_PRIVATE.csv"),

code(
    "os.chdir(workdir)  # s'assurer du bon répertoire\n"
    "\n"
    "# 1. patients_PRIVATE.csv\n"
    "if not os.path.exists('eda_local/patients_PRIVATE.csv'):\n"
    "    print('Génération de patients_PRIVATE.csv...')\n"
    "    !python /content/src/data/patients.py\n"
    "else:\n"
    "    print('patients_PRIVATE.csv déjà présent')\n"
    "\n"
    "print('Contenu de eda_local/ :')\n"
    "!ls eda_local/\n"
    "\n"
    "# 2. split_v2_PRIVATE.csv\n"
    "print('\\nGénération split v2 (~1 min)...')\n"
    "!python /content/src/data/split_v2.py\n"
    "\n"
    "assert os.path.exists('eda_local/split_v2_PRIVATE.csv'), 'ÉCHEC : split_v2_PRIVATE.csv non créé'\n"
    "print('\\nOK — split_v2_PRIVATE.csv créé')"
),

# ── 4. Comparaison ────────────────────────────────────────────────────────
md("## 4. Comparaison v1 vs v2"),

code(
    "import pandas as pd\n"
    "\n"
    "v1 = pd.read_csv('eda_local/split_PRIVATE.csv',    keep_default_na=False)\n"
    "v2 = pd.read_csv('eda_local/split_v2_PRIVATE.csv', keep_default_na=False)\n"
    "v2['patient'] = v2['cls'] + '_' + v2['num'].astype(str)\n"
    "\n"
    "print('=== V1 : groupé par num (36 numéros) ===')\n"
    "print('Numéros par split :', v1.groupby('split').num.nunique().to_dict())\n"
    "print(pd.crosstab(v1.split, v1.cls).reindex(['train','val','test']))\n"
    "\n"
    "print()\n"
    "print('=== V2 : groupé par (cls,num) — 58 patients réels ===')\n"
    "print('Patients par split :', v2.groupby('split').patient.nunique().to_dict())\n"
    "print(pd.crosstab(v2.split, v2.cls).reindex(['train','val','test']))\n"
    "\n"
    "assert v2.groupby('patient').split.nunique().max() == 1\n"
    "print('\\nAnti-fuite OK')"
),

# ── 5. Filtrage W0 ────────────────────────────────────────────────────────
md("## 5. Effet du filtrage W0"),

code(
    "from preprocessing_v2 import filter_seqs\n"
    "\n"
    "print('Séquences W dans v2 :')\n"
    "print(v2.seq.value_counts().sort_index())\n"
    "print()\n"
    "v2_f = filter_seqs(v2)\n"
    "print()\n"
    "print(pd.crosstab(v2_f.split, v2_f.cls).reindex(['train','val','test']))"
),

# ── 6. Augmentation ───────────────────────────────────────────────────────
md("## 6. Vérification de l'augmentation v2"),

code(
    "import matplotlib\n"
    "matplotlib.use('Agg')\n"
    "import matplotlib.pyplot as plt\n"
    "from PIL import Image\n"
    "from preprocessing_v2 import build_transform_v2, compute_train_stats\n"
    "\n"
    "stats = compute_train_stats(v2_f, workdir)\n"
    "print(f'Stats train : mean={stats[0]:.4f}  std={stats[1]:.4f}')\n"
    "\n"
    "row = v2_f[v2_f.split == 'train'].iloc[100]\n"
    "img = Image.open(f\"{workdir}/{row.path}\")\n"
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
md("## 7. Téléchargement des résultats privés\n\n"
   "| Fichier | Destination locale |\n"
   "|---|---|\n"
   "| `split_v2_PRIVATE.csv` | `data/eda_local/` |\n"
   "| `augmentation_v2_PRIVATE.png` | `resultats_prives/` |"),

code(
    "from google.colab import files\n"
    "import shutil\n"
    "\n"
    "shutil.copy(f'{workdir}/eda_local/split_v2_PRIVATE.csv',\n"
    "            '/content/split_v2_PRIVATE.csv')\n"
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
