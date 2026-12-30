"""Génère notebooks/07_cnn_v2.ipynb"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(src):
    return {"cell_type": "code", "metadata": {}, "source": src,
            "outputs": [], "execution_count": None}


cnn_v2_src    = (REPO / "src/models/cnn_v2.py").read_text()
cnn_src       = (REPO / "src/models/cnn.py").read_text()
train_v2_src  = (REPO / "src/training/train_v2.py").read_text()
prep_v2_src   = (REPO / "src/data/preprocessing_v2.py").read_text()
transfer_src  = (REPO / "src/models/transfer.py").read_text()
patients_src  = (REPO / "src/data/patients.py").read_text()
split_v2_src  = (REPO / "src/data/split_v2.py").read_text()

cells = [

md("# 07. CNN v2 — Approche 1 améliorée\n\n"
   "**Améliorations par rapport à v1 :**\n"
   "- Split v2 (58 patients réels)\n"
   "- Filtrage W0\n"
   "- SmallCNNv2 : 5 blocs, dropout progressif\n"
   "- Focal Loss + class weights\n"
   "- CosineAnnealingLR\n"
   "- Augmentation renforcée"),

md("## 1. Environnement"),
code(
    "from google.colab import drive\n"
    "import os, sys, pathlib\n"
    "\n"
    "drive.mount('/content/drive')\n"
    "!unzip -oq \"/content/drive/MyDrive/projet_irm/projet_data.zip\" -d /content/projet\n"
    "\n"
    "workdir = None\n"
    "for c in ['/content/projet', '/content/projet/data']:\n"
    "    if pathlib.Path(c, 'dataset2').exists():\n"
    "        workdir = c; break\n"
    "if workdir is None: raise RuntimeError('dataset2/ introuvable')\n"
    "\n"
    "os.chdir(workdir)\n"
    "os.makedirs('/content/src/data',     exist_ok=True)\n"
    "os.makedirs('/content/src/models',   exist_ok=True)\n"
    "os.makedirs('/content/src/training', exist_ok=True)\n"
    "sys.path += ['/content/src/data', '/content/src/models', '/content/src/training']\n"
    "print('workdir :', workdir)"
),

code("!pip install -q torch torchvision scikit-learn matplotlib pandas pillow"),

md("## 2. Écriture des scripts"),
code("%%writefile /content/src/data/preprocessing_v2.py\n"    + prep_v2_src),
code("%%writefile /content/src/data/patients.py\n"            + patients_src),
code("%%writefile /content/src/data/split_v2.py\n"            + split_v2_src),
code("%%writefile /content/src/models/cnn.py\n"               + cnn_src),
code("%%writefile /content/src/models/cnn_v2.py\n"            + cnn_v2_src),
code("%%writefile /content/src/models/transfer.py\n"          + transfer_src),
code("%%writefile /content/src/training/train_v2.py\n"        + train_v2_src),

md("## 3. Vérification du split v2\n\n"
   "> Si `split_v2_PRIVATE.csv` est absent, il est régénéré automatiquement."),
code(
    "import pandas as pd\n"
    "\n"
    "os.chdir(workdir)\n"
    "split_path = 'eda_local/split_v2_PRIVATE.csv'\n"
    "\n"
    "if not os.path.exists(split_path):\n"
    "    print('split_v2_PRIVATE.csv absent → régénération...')\n"
    "    if not os.path.exists('eda_local/patients_PRIVATE.csv'):\n"
    "        print('  génération patients_PRIVATE.csv...')\n"
    "        !python /content/src/data/patients.py\n"
    "    print('  génération split_v2_PRIVATE.csv (~1 min)...')\n"
    "    !python /content/src/data/split_v2.py\n"
    "\n"
    "df = pd.read_csv(split_path, keep_default_na=False)\n"
    "print('Split v2 :', df.split.value_counts().to_dict())\n"
    "print(pd.crosstab(df.split, df.cls).reindex(['train','val','test']))"
),

md("## 4. Entraînement — 4 plis (scratch_v2, focal loss, class weights)"),
code(
    "import subprocess, json, sys\n"
    "\n"
    "ROOT = workdir\n"
    "\n"
    "results = []\n"
    "for fold in range(4):\n"
    "    out = f'/content/runs/cnn_v2_fold{fold}'\n"
    "    os.makedirs(out, exist_ok=True)\n"
    "    cmd = [\n"
    "        sys.executable, '/content/src/training/train_v2.py',\n"
    "        '--root', ROOT,\n"
    "        '--out',  out,\n"
    "        '--model', 'scratch_v2',\n"
    "        '--loss',  'focal',\n"
    "        '--class-weights',\n"
    "        '--filter-w0',\n"
    "        '--fold',  str(fold),\n"
    "        '--epochs', '40',\n"
    "        '--patience', '10',\n"
    "        '--lr', '1e-3',\n"
    "    ]\n"
    "    print(f'\\n=== Pli {fold} ===')\n"
    "    r = subprocess.run(cmd, text=True, capture_output=True)\n"
    "    print(r.stdout[-3000:] if r.stdout else '')\n"
    "    if r.returncode != 0:\n"
    "        print('STDERR:', r.stderr[-2000:])\n"
    "        raise RuntimeError(f'Pli {fold} a échoué (code {r.returncode})')\n"
    "    rep = json.loads(open(f'{out}/val_report.json').read())\n"
    "    results.append(rep)\n"
    "    print(f'Pli {fold} → macro-F1 val = {rep[\"image_macro_f1\"]:.3f}')\n"
    "\n"
    "import numpy as np\n"
    "f1s = [r['image_macro_f1'] for r in results]\n"
    "print(f'\\nMoyenne macro-F1 val : {np.mean(f1s):.3f} ± {np.std(f1s):.3f}')"
),

md("## 5. Comparaison v1 vs v2"),
code(
    "import numpy as np\n"
    "\n"
    "# Résultats v1 (depuis les fichiers existants dans le repo)\n"
    "v1_f1s = [0.223, 0.270, 0.285, 0.219]  # plis 0-3 v1\n"
    "\n"
    "v2_f1s = [r['image_macro_f1'] for r in results]\n"
    "\n"
    "print('=== Comparaison macro-F1 validation ===')\n"
    "print(f'V1 CNN scratch  : {np.mean(v1_f1s):.3f} ± {np.std(v1_f1s):.3f}')\n"
    "print(f'V2 CNN scratch  : {np.mean(v2_f1s):.3f} ± {np.std(v2_f1s):.3f}')\n"
    "print(f'Gain moyen      : {np.mean(v2_f1s) - np.mean(v1_f1s):+.3f}')\n"
    "\n"
    "print('\\nDétail par pli :')\n"
    "print(f'{\"Pli\":>5} {\"V1\":>8} {\"V2\":>8} {\"Gain\":>8}')\n"
    "for i, (f1_v1, f1_v2) in enumerate(zip(v1_f1s, v2_f1s)):\n"
    "    print(f'{i:>5} {f1_v1:>8.3f} {f1_v2:>8.3f} {f1_v2-f1_v1:>+8.3f}')"
),

md("## 6. Téléchargement des résultats et modèles\n\n"
   "| Fichier | Destination locale |\n"
   "|---|---|\n"
   "| `cnn_v2_results.json` | `results/v2/` |\n"
   "| `cnn_v2_fold{0-3}/best.pt` | `runs/cv_v2/` |\n"
   "| `cnn_v2_fold{0-3}/val_report.json` | `runs/cv_v2/` |"),
code(
    "from google.colab import files\n"
    "import shutil, json\n"
    "\n"
    "# Sauvegarder le résumé\n"
    "summary = {\n"
    "    'model': 'SmallCNNv2',\n"
    "    'loss': 'focal',\n"
    "    'class_weights': True,\n"
    "    'filter_w0': True,\n"
    "    'folds': results,\n"
    "    'mean_macro_f1': float(np.mean(v2_f1s)),\n"
    "    'std_macro_f1':  float(np.std(v2_f1s)),\n"
    "}\n"
    "with open('/content/cnn_v2_results.json', 'w') as f:\n"
    "    json.dump(summary, f, indent=2)\n"
    "\n"
    "files.download('/content/cnn_v2_results.json')\n"
    "\n"
    "# Zipper les runs pour téléchargement\n"
    "shutil.make_archive('/content/runs_cnn_v2', 'zip', '/content/runs')\n"
    "files.download('/content/runs_cnn_v2.zip')"
),

]

nb = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU"
    },
    "cells": cells
}

out = REPO / "notebooks/07_cnn_v2.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(f"Créé : {out}")
