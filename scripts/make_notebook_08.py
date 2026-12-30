"""Génère notebooks/08_transfer_v2.ipynb"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(src):
    return {"cell_type": "code", "metadata": {}, "source": src,
            "outputs": [], "execution_count": None}


prep_v2_src   = (REPO / "src/data/preprocessing_v2.py").read_text()
patients_src  = (REPO / "src/data/patients.py").read_text()
split_v2_src  = (REPO / "src/data/split_v2.py").read_text()
cnn_src       = (REPO / "src/models/cnn.py").read_text()
cnn_v2_src    = (REPO / "src/models/cnn_v2.py").read_text()
transfer_src  = (REPO / "src/models/transfer.py").read_text()
train_v2_src  = (REPO / "src/training/train_v2.py").read_text()

cells = [

md("# 08. Transfer Learning v2 — EfficientNet-B0 et ResNet18 fine-tuning\n\n"
   "**Approche 2 v2 :** EfficientNet-B0 gelé (plus adapté que ResNet18 aux petits datasets)\n\n"
   "**Approche 3 v2 :** ResNet18 fine-tuning avec Focal Loss + class weights + CosineAnnealingLR\n\n"
   "Même split v2, même filtrage W0, même protocole que le CNN v2."),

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
    "for d in ['/content/src/data','/content/src/models','/content/src/training']:\n"
    "    os.makedirs(d, exist_ok=True)\n"
    "sys.path += ['/content/src/data','/content/src/models','/content/src/training']\n"
    "print('workdir :', workdir)"
),

md("## 2. Écriture des scripts"),
code("%%writefile /content/src/data/preprocessing_v2.py\n"  + prep_v2_src),
code("%%writefile /content/src/data/patients.py\n"          + patients_src),
code("%%writefile /content/src/data/split_v2.py\n"          + split_v2_src),
code("%%writefile /content/src/models/cnn.py\n"             + cnn_src),
code("%%writefile /content/src/models/cnn_v2.py\n"          + cnn_v2_src),
code("%%writefile /content/src/models/transfer.py\n"        + transfer_src),
code("%%writefile /content/src/training/train_v2.py\n"      + train_v2_src),

md("## 3. Split v2"),
code(
    "import pandas as pd\n"
    "\n"
    "os.chdir(workdir)\n"
    "split_path = 'eda_local/split_v2_PRIVATE.csv'\n"
    "if not os.path.exists(split_path):\n"
    "    print('Régénération split v2...')\n"
    "    if not os.path.exists('eda_local/patients_PRIVATE.csv'):\n"
    "        !python /content/src/data/patients.py\n"
    "    !python /content/src/data/split_v2.py\n"
    "\n"
    "df = pd.read_csv(split_path, keep_default_na=False)\n"
    "print('Split v2 :', df.split.value_counts().to_dict())"
),

md("## 4. Approche 2 v2 — EfficientNet-B0 gelé (4 plis)"),
code(
    "import subprocess, json, sys, numpy as np\n"
    "\n"
    "def train_folds(model_name, loss, extra_args, label):\n"
    "    results = []\n"
    "    for fold in range(4):\n"
    "        out = f'/content/runs/{model_name}_fold{fold}'\n"
    "        os.makedirs(out, exist_ok=True)\n"
    "        cmd = [\n"
    "            sys.executable, '/content/src/training/train_v2.py',\n"
    "            '--root', workdir,\n"
    "            '--out',  out,\n"
    "            '--model', model_name,\n"
    "            '--loss',  loss,\n"
    "            '--class-weights',\n"
    "            '--filter-w0',\n"
    "            '--fold',  str(fold),\n"
    "            '--epochs', '40',\n"
    "            '--patience', '10',\n"
    "            '--lr', '1e-3',\n"
    "        ] + extra_args\n"
    "        print(f'  Pli {fold}...', end=' ', flush=True)\n"
    "        r = subprocess.run(cmd, text=True, capture_output=True)\n"
    "        if r.returncode != 0:\n"
    "            print('ERREUR')\n"
    "            print(r.stderr[-2000:])\n"
    "            raise RuntimeError(f'{label} pli {fold} a échoué')\n"
    "        rep = json.loads(open(f'{out}/val_report.json').read())\n"
    "        results.append(rep)\n"
    "        print(f'macro-F1={rep[\"image_macro_f1\"]:.3f}')\n"
    "    f1s = [r['image_macro_f1'] for r in results]\n"
    "    print(f'{label} → {np.mean(f1s):.3f} ± {np.std(f1s):.3f}')\n"
    "    return results\n"
    "\n"
    "print('=== EfficientNet-B0 gelé ===')\n"
    "results_eff = train_folds('efficientnet', 'focal', [], 'EfficientNet-B0')"
),

md("## 5. Approche 3 v2 — ResNet18 fine-tuning"),
code(
    "print('=== ResNet18 fine-tuning ===')\n"
    "results_ft = train_folds(\n"
    "    'resnet18_ft', 'focal',\n"
    "    ['--lr-backbone', '1e-5'],\n"
    "    'ResNet18 fine-tuning'\n"
    ")"
),

md("## 6. Comparaison complète v1 vs v2"),
code(
    "import numpy as np\n"
    "\n"
    "# Résultats v1\n"
    "v1 = {\n"
    "    'CNN scratch'       : [0.223, 0.270, 0.285, 0.219],\n"
    "    'ResNet18 gelé'     : [0.233, 0.048, 0.226, 0.028],  # mean±std v1\n"
    "    'ResNet18 ft'       : [0.226, 0.028, 0.226, 0.028],\n"
    "}\n"
    "\n"
    "# Résultats v2\n"
    "cnn_v2_f1s = [0.233, 0.307, 0.202, 0.204]  # depuis notebook 07\n"
    "eff_f1s    = [r['image_macro_f1'] for r in results_eff]\n"
    "ft_f1s     = [r['image_macro_f1'] for r in results_ft]\n"
    "\n"
    "print('=== Comparaison macro-F1 validation (moyenne ± écart-type) ===')\n"
    "print(f'V1 CNN scratch       : {np.mean([0.223,0.270,0.285,0.219]):.3f} ± {np.std([0.223,0.270,0.285,0.219]):.3f}')\n"
    "print(f'V1 ResNet18 gelé     : 0.233 ± 0.048')\n"
    "print(f'V1 ResNet18 ft       : 0.226 ± 0.028')\n"
    "print()\n"
    "print(f'V2 CNN scratch       : {np.mean(cnn_v2_f1s):.3f} ± {np.std(cnn_v2_f1s):.3f}')\n"
    "print(f'V2 EfficientNet-B0   : {np.mean(eff_f1s):.3f} ± {np.std(eff_f1s):.3f}')\n"
    "print(f'V2 ResNet18 ft       : {np.mean(ft_f1s):.3f} ± {np.std(ft_f1s):.3f}')"
),

md("## 7. Téléchargement\n\n"
   "| Fichier | Destination locale |\n"
   "|---|---|\n"
   "| `transfer_v2_results.json` | `results/v2/` |\n"
   "| `runs_transfer_v2.zip` | Extraire dans `runs/cv_v2/` |"),
code(
    "from google.colab import files\n"
    "import shutil, json\n"
    "\n"
    "summary = {\n"
    "    'efficientnet': {\n"
    "        'folds': results_eff,\n"
    "        'mean_macro_f1': float(np.mean(eff_f1s)),\n"
    "        'std_macro_f1':  float(np.std(eff_f1s)),\n"
    "    },\n"
    "    'resnet18_ft': {\n"
    "        'folds': results_ft,\n"
    "        'mean_macro_f1': float(np.mean(ft_f1s)),\n"
    "        'std_macro_f1':  float(np.std(ft_f1s)),\n"
    "    },\n"
    "}\n"
    "with open('/content/transfer_v2_results.json', 'w') as f:\n"
    "    json.dump(summary, f, indent=2)\n"
    "files.download('/content/transfer_v2_results.json')\n"
    "\n"
    "shutil.make_archive('/content/runs_transfer_v2', 'zip', '/content/runs')\n"
    "files.download('/content/runs_transfer_v2.zip')"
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

out = REPO / "notebooks/08_transfer_v2.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(f"Créé : {out}")
