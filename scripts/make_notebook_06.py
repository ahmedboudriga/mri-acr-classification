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

md("# 06. Données v2 — Correction du split et prétraitement amélioré\n\n"
   "**Corrections par rapport à v1 :**\n"
   "- Identifiant patient corrigé : `(cls, num)` au lieu de `num` seul → 58 patients réels\n"
   "- Filtrage des séquences W0 (avant injection, signal différent)\n"
   "- Augmentation renforcée : flip vertical, blur gaussien, affine élargie"),

md("## 1. Environnement et données"),
code("from google.colab import drive\n"
     "drive.mount('/content/drive')\n"
     "!unzip -oq \"/content/drive/MyDrive/projet_irm/projet_data.zip\" -d /content/projet"),

code("!mkdir -p /content/src/data\n"
     "import sys\n"
     "sys.path.insert(0, '/content/src/data')"),

md("## 2. Script split_v2.py"),
code("%%writefile /content/src/data/split_v2.py\n" + split_v2_src),

md("## 3. Script preprocessing_v2.py"),
code("%%writefile /content/src/data/preprocessing_v2.py\n" + prep_v2_src),

md("## 4. Génération du split v2"),
code("import os\n"
     "os.makedirs('/content/projet/eda_local', exist_ok=True)\n"
     "os.chdir('/content/projet')\n"
     "!python /content/src/data/split_v2.py"),

md("## 5. Comparaison v1 vs v2"),
code("import pandas as pd\n\n"
     "v1 = pd.read_csv('/content/projet/eda_local/split_PRIVATE.csv', keep_default_na=False)\n"
     "v2 = pd.read_csv('/content/projet/eda_local/split_v2_PRIVATE.csv', keep_default_na=False)\n"
     "v2['patient'] = v2['cls'] + '_' + v2['num'].astype(str)\n\n"
     "print('=== V1 : groupé par num (36 numéros) ===')\n"
     "print('Numéros par split :', v1.groupby('split').num.nunique().to_dict())\n"
     "print(pd.crosstab(v1.split, v1.cls).reindex(['train','val','test']))\n\n"
     "print()\n"
     "print('=== V2 : groupé par (cls,num) — 58 patients réels ===')\n"
     "print('Patients par split :', v2.groupby('split').patient.nunique().to_dict())\n"
     "print(pd.crosstab(v2.split, v2.cls).reindex(['train','val','test']))\n\n"
     "print()\n"
     "print('Vérification anti-fuite v2 :')\n"
     "assert v2.groupby('patient').split.nunique().max() == 1\n"
     "print('OK — aucun patient dans deux splits')"),

md("## 6. Effet du filtrage W0"),
code("from preprocessing_v2 import filter_seqs\n\n"
     "print('Distribution des séquences W :')\n"
     "print(v2.seq.value_counts().sort_index())\n"
     "print()\n"
     "v2_f = filter_seqs(v2)\n"
     "print('\\nAprès filtrage :')\n"
     "print(pd.crosstab(v2_f.split, v2_f.cls).reindex(['train','val','test']))"),

md("## 7. Vérification de l'augmentation v2"),
code("import matplotlib\n"
     "matplotlib.use('Agg')\n"
     "import matplotlib.pyplot as plt\n"
     "from PIL import Image\n"
     "from preprocessing_v2 import build_transform_v2, compute_train_stats\n\n"
     "stats = compute_train_stats(v2_f, '/content/projet/data')\n"
     "row = v2_f[v2_f.split=='train'].iloc[100]\n"
     "img = Image.open(f\"/content/projet/data/{row.path}\")\n"
     "tfm = build_transform_v2('scratch', train=True, stats=stats)\n\n"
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
     "print('OK')"),

md("## 8. Téléchargement des résultats privés\n\n"
   "> Placer `split_v2_PRIVATE.csv` dans `data/eda_local/`  \n"
   "> Placer `augmentation_v2_PRIVATE.png` dans `resultats_prives/`"),
code("from google.colab import files\n"
     "files.download('/content/projet/eda_local/split_v2_PRIVATE.csv')\n"
     "files.download('/content/augmentation_v2_PRIVATE.png')"),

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
