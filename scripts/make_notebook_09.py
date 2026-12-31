"""Génère notebooks/09_optimisation_v2.ipynb"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(src):
    return {"cell_type": "code", "metadata": {}, "source": src,
            "outputs": [], "execution_count": None}


prep_v2_src  = (REPO / "src/data/preprocessing_v2.py").read_text()
patients_src = (REPO / "src/data/patients.py").read_text()
split_v2_src = (REPO / "src/data/split_v2.py").read_text()
cnn_src      = (REPO / "src/models/cnn.py").read_text()
cnn_v2_src   = (REPO / "src/models/cnn_v2.py").read_text()
transfer_src = (REPO / "src/models/transfer.py").read_text()
test_v2_src  = (REPO / "src/evaluation/test_v2.py").read_text()

cells = [

md("# 09. Optimisation v2 — Sélection du modèle et évaluation finale\n\n"
   "Ce notebook :\n"
   "1. Vérifie la cohérence des 4 plis CNN v2\n"
   "2. Construit le tableau comparatif complet v1 vs v2\n"
   "3. Sélectionne le meilleur modèle v2\n"
   "4. Évalue l'ensemble CNN v2 sur le **test** (une seule fois)\n\n"
   "> **Important** : la cellule d'évaluation test ne peut être exécutée qu'une seule fois.\n"
   "> Elle est bloquée si `test_cnn_v2_ensemble.json` existe déjà."),

md("## 1. Environnement"),
code(
    "import os, sys, pathlib, subprocess, json\n"
    "import numpy as np\n"
    "import pandas as pd\n"
    "\n"
    "# ── Kaggle ──────────────────────────────────────────────────────────\n"
    "if pathlib.Path('/kaggle/input').exists():\n"
    "    data_root = None\n"
    "    for root, dirs, _ in os.walk('/kaggle/input'):\n"
    "        if 'dataset2' in dirs:\n"
    "            data_root = root; break\n"
    "    if data_root is None:\n"
    "        raise RuntimeError('dataset2/ introuvable dans /kaggle/input/')\n"
    "    work_root = '/kaggle/working/projet'\n"
    "    os.makedirs(f'{work_root}/eda_local', exist_ok=True)\n"
    "    # Copier eda_local/ si présent dans le dataset\n"
    "    import shutil\n"
    "    for f in pathlib.Path(data_root, 'eda_local').iterdir() if pathlib.Path(data_root, 'eda_local').exists() else []:\n"
    "        shutil.copy(f, f'{work_root}/eda_local/{f.name}')\n"
    "    runs_v2  = '/kaggle/working/runs_v2'\n"
    "    env      = 'kaggle'\n"
    "\n"
    "# ── Colab ───────────────────────────────────────────────────────────\n"
    "elif pathlib.Path('/content').exists():\n"
    "    from google.colab import drive\n"
    "    drive.mount('/content/drive')\n"
    "    !unzip -oq \"/content/drive/MyDrive/projet_irm/projet_data.zip\" -d /content/projet\n"
    "    for c in ['/content/projet', '/content/projet/data']:\n"
    "        if pathlib.Path(c, 'dataset2').exists():\n"
    "            data_root = c; break\n"
    "    work_root = data_root\n"
    "    runs_v2   = '/content/runs_v2'\n"
    "    env       = 'colab'\n"
    "else:\n"
    "    raise RuntimeError('Environnement non reconnu')\n"
    "\n"
    "os.makedirs(runs_v2, exist_ok=True)\n"
    "for d in ['src/data','src/models','src/evaluation']:\n"
    "    os.makedirs(f'/tmp/{d}', exist_ok=True)\n"
    "sys.path += ['/tmp/src/data', '/tmp/src/models', '/tmp/src/evaluation']\n"
    "print(f'env={env} | data_root={data_root} | work_root={work_root}')"
),

md("## 2. Écriture des scripts"),
code("%%writefile /tmp/src/data/preprocessing_v2.py\n"  + prep_v2_src),
code("%%writefile /tmp/src/data/patients.py\n"          + patients_src),
code("%%writefile /tmp/src/data/split_v2.py\n"          + split_v2_src),
code("%%writefile /tmp/src/models/cnn.py\n"             + cnn_src),
code("%%writefile /tmp/src/models/cnn_v2.py\n"          + cnn_v2_src),
code("%%writefile /tmp/src/models/transfer.py\n"        + transfer_src),
code("%%writefile /tmp/src/evaluation/test_v2.py\n"     + test_v2_src),

md("## 3. Chargement des runs v2\n\n"
   "> Téléverser `runs_cnn_v2.zip` depuis le notebook 07 dans `/kaggle/working/` ou `/content/`."),
code(
    "# Chercher les runs v2 dans /kaggle/input/ ou /kaggle/working/\n"
    "import shutil as _shutil\n"
    "zip_runs = None\n"
    "for candidate in list(pathlib.Path('/kaggle/input').rglob('runs_cnn_v2.zip')) + [\n"
    "    pathlib.Path('/kaggle/working/runs_cnn_v2.zip'),\n"
    "    pathlib.Path('/content/runs_cnn_v2.zip'),\n"
    "]:\n"
    "    if pathlib.Path(candidate).exists():\n"
    "        zip_runs = str(candidate); break\n"
    "\n"
    "if zip_runs:\n"
    "    print(f'Extraction de {zip_runs}...')\n"
    "    _shutil.unpack_archive(zip_runs, runs_v2)\n"
    "    print('Runs extraits dans', runs_v2)\n"
    "else:\n"
    "    print('[INFO] runs_cnn_v2.zip non trouvé — vérifier Add Input')\n"
    "\n"
    "# Vérifier les checkpoints\n"
    "missing = []\n"
    "for fold in range(4):\n"
    "    # Le zip peut avoir extrait dans un sous-dossier\n"
    "    for pt in [\n"
    "        pathlib.Path(runs_v2) / f'cnn_v2_fold{fold}/best.pt',\n"
    "        pathlib.Path(runs_v2) / f'runs/cnn_v2_fold{fold}/best.pt',\n"
    "    ]:\n"
    "        if pt.exists():\n"
    "            print(f'  cnn_v2_fold{fold}/best.pt : OK ({pt})')\n"
    "            break\n"
    "    else:\n"
    "        print(f'  cnn_v2_fold{fold}/best.pt : MANQUANT')\n"
    "        missing.append(fold)\n"
    "\n"
    "# Mettre à jour runs_v2 si les fichiers sont dans un sous-dossier\n"
    "for sub in ['runs', '']:\n"
    "    p = pathlib.Path(runs_v2) / sub / 'cnn_v2_fold0/best.pt'\n"
    "    if p.exists():\n"
    "        runs_v2 = str(pathlib.Path(runs_v2) / sub)\n"
    "        print(f'runs_v2 mis à jour : {runs_v2}')\n"
    "        break\n"
    "\n"
    "# Générer le split v2 si absent\n"
    "split_path = f'{work_root}/eda_local/split_v2_PRIVATE.csv'\n"
    "if not os.path.exists(split_path):\n"
    "    print('\\nGénération split v2...')\n"
    "    orig = os.getcwd()\n"
    "    os.chdir(data_root)\n"
    "    if not os.path.exists(f'{work_root}/eda_local/patients_PRIVATE.csv'):\n"
    "        !python /tmp/src/data/patients.py\n"
    "    os.chdir(work_root)\n"
    "    !python /tmp/src/data/split_v2.py\n"
    "    os.chdir(orig)\n"
    "    print('split_v2_PRIVATE.csv généré')\n"
    "else:\n"
    "    print('split_v2_PRIVATE.csv OK')\n"
    "\n"
    "os.environ['SPLIT_CSV'] = split_path\n"
    "os.environ['RUNS_V2']   = runs_v2\n"
    "print(f'SPLIT_CSV={split_path}')\n"
    "print(f'RUNS_V2  ={runs_v2}')"
),

md("## 4. Vérification cohérence (validation)"),
code(
    "r = subprocess.run(\n"
    "    ['python', '/tmp/src/evaluation/test_v2.py',\n"
    "     '--mode', 'verif', '--root', data_root],\n"
    "    text=True, capture_output=True,\n"
    "    env={**os.environ,\n"
    "         'PYTHONPATH': '/tmp/src/data:/tmp/src/models:/tmp/src/evaluation'}\n"
    ")\n"
    "print(r.stdout)\n"
    "if r.returncode != 0:\n"
    "    print('STDERR:', r.stderr[-1000:])"
),

md("## 5. Tableau comparatif v1 vs v2"),
code(
    "# Résultats v1 (depuis fichiers existants)\n"
    "v1_results = {\n"
    "    'CNN scratch'       : {'mean': 0.249, 'std': 0.029, 'acc': 0.352},\n"
    "    'ResNet18 gelé'     : {'mean': 0.233, 'std': 0.048, 'acc': 0.300},\n"
    "    'ResNet18 ft'       : {'mean': 0.226, 'std': 0.028, 'acc': 0.307},\n"
    "}\n"
    "\n"
    "# Résultats v2 (depuis JSON téléchargés)\n"
    "cnn_v2_f1s = [0.233, 0.307, 0.202, 0.204]\n"
    "eff_f1s    = None\n"
    "ft_f1s     = None\n"
    "\n"
    "# Charger depuis transfer_v2_results.json si disponible\n"
    "for p in ['/kaggle/working/transfer_v2_results.json',\n"
    "          '/content/transfer_v2_results.json']:\n"
    "    if os.path.exists(p):\n"
    "        d = json.loads(open(p).read())\n"
    "        eff_f1s = [f['image_macro_f1'] for f in d['efficientnet']['folds']]\n"
    "        ft_f1s  = [f['image_macro_f1'] for f in d['resnet18_ft']['folds']]\n"
    "        break\n"
    "\n"
    "v2_results = {\n"
    "    'CNN scratch v2'    : {'mean': np.mean(cnn_v2_f1s), 'std': np.std(cnn_v2_f1s)},\n"
    "    'EfficientNet-B0'   : {'mean': np.mean(eff_f1s) if eff_f1s else None,\n"
    "                           'std':  np.std(eff_f1s)  if eff_f1s else None},\n"
    "    'ResNet18 ft v2'    : {'mean': np.mean(ft_f1s) if ft_f1s else None,\n"
    "                           'std':  np.std(ft_f1s)  if ft_f1s else None},\n"
    "}\n"
    "\n"
    "print('=' * 65)\n"
    "print(f'{\"Modèle\":<22} {\"Macro-F1\":>10} {\"±\":>6} {\"Accuracy\":>10}')\n"
    "print('=' * 65)\n"
    "print('--- V1 ---')\n"
    "for name, r in v1_results.items():\n"
    "    print(f'{name:<22} {r[\"mean\"]:>10.3f} {r[\"std\"]:>6.3f} {r[\"acc\"]:>10.3f}')\n"
    "print('--- V2 ---')\n"
    "for name, r in v2_results.items():\n"
    "    if r['mean'] is not None:\n"
    "        print(f'{name:<22} {r[\"mean\"]:>10.3f} {r[\"std\"]:>6.3f}')\n"
    "print('=' * 65)\n"
    "\n"
    "# Meilleur modèle v2\n"
    "best_v2 = max(v2_results.items(), key=lambda x: x[1]['mean'] or 0)\n"
    "print(f'\\nMeilleur modèle v2 : {best_v2[0]} ({best_v2[1][\"mean\"]:.3f})')\n"
    "print('Modèle retenu pour le test v2 : CNN scratch v2 (ensemble 4 plis)')"
),

md("## 6. Évaluation sur le test v2\n\n"
   "> **Cette cellule ne peut être exécutée qu'une seule fois.**\n"
   "> Elle vérifie que `test_cnn_v2_ensemble.json` n'existe pas avant d'écrire."),
code(
    "out_json = '/kaggle/working/test_cnn_v2_ensemble.json'\n"
    "if os.path.exists(out_json):\n"
    "    print('Test déjà évalué :', out_json)\n"
    "    print(json.dumps(json.loads(open(out_json).read()), indent=2))\n"
    "else:\n"
    "    r = subprocess.run(\n"
    "        ['python', '/tmp/src/evaluation/test_v2.py',\n"
    "         '--mode', 'test', '--root', data_root],\n"
    "        text=True, capture_output=True,\n"
    "        env={**os.environ,\n"
    "             'PYTHONPATH': '/tmp/src/data:/tmp/src/models:/tmp/src/evaluation',\n"
    "             'RUNS_V2': runs_v2,\n"
    "             'SPLIT_CSV': split_path,\n"
    "             'OUT_JSON': out_json}\n"
    "    )\n"
    "    print(r.stdout)\n"
    "    if r.returncode != 0:\n"
    "        print('STDERR:', r.stderr[-2000:])"
),

md("## 7. Comparaison finale v1 test vs v2 test"),
code(
    "# Résultat test v1 (fixé)\n"
    "v1_test = {'image_accuracy': 0.188, 'image_macro_f1': 0.182, 'exam_macro_f1': 0.146}\n"
    "\n"
    "if os.path.exists(out_json):\n"
    "    v2_test = json.loads(open(out_json).read())\n"
    "    print('=== RÉSULTATS TEST ===')\n"
    "    print(f'{\"Métrique\":<25} {\"V1\":>8} {\"V2\":>8} {\"Gain\":>8}')\n"
    "    print('-' * 55)\n"
    "    for k in ['image_accuracy', 'image_macro_f1', 'exam_macro_f1']:\n"
    "        v1v = v1_test[k]\n"
    "        v2v = v2_test.get(k, 0)\n"
    "        print(f'{k:<25} {v1v:>8.3f} {v2v:>8.3f} {v2v-v1v:>+8.3f}')\n"
    "else:\n"
    "    print('Test v2 pas encore évalué.')"
),

md("## 8. Téléchargement\n\n"
   "| Fichier | Destination locale |\n"
   "|---|---|\n"
   "| `test_cnn_v2_ensemble.json` | `results/v2/` |"),
code(
    "import shutil\n"
    "\n"
    "if os.path.exists(out_json):\n"
    "    shutil.copy(out_json, '/kaggle/working/test_cnn_v2_ensemble.json')\n"
    "    print('Télécharger depuis Kaggle Output : test_cnn_v2_ensemble.json')\n"
    "else:\n"
    "    print('Rien à télécharger — test non encore évalué.')"
),

]

nb = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"}
    },
    "cells": cells
}

out = REPO / "notebooks/09_optimisation_v2.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(f"Créé : {out}")
