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
train_v2_src = (REPO / "src/training/train_v2.py").read_text()
test_v2_src  = (REPO / "src/evaluation/test_v2.py").read_text()

cells = [

md("# 09. Optimisation v2 — Sélection du modèle et évaluation finale\n\n"
   "Ce notebook :\n"
   "1. Réentraîne les 4 plis CNN v2 (autosuffisant — pas besoin de zip externe)\n"
   "2. Construit le tableau comparatif complet v1 vs v2\n"
   "3. Évalue l'ensemble CNN v2 sur le **test** (une seule fois)\n\n"
   "> **Important** : la cellule test ne peut être exécutée qu'une seule fois."),

# ── 1. Environnement ──────────────────────────────────────────────────────
md("## 1. Environnement"),
code(
    "import os, sys, pathlib, subprocess, json\n"
    "import numpy as np, pandas as pd\n"
    "\n"
    "# Détecter Kaggle\n"
    "data_root = None\n"
    "for root, dirs, _ in os.walk('/kaggle/input'):\n"
    "    if 'dataset2' in dirs:\n"
    "        data_root = root; break\n"
    "if data_root is None:\n"
    "    raise RuntimeError('dataset2/ introuvable dans /kaggle/input/')\n"
    "\n"
    "work_root = '/kaggle/working/projet'\n"
    "runs_v2   = '/kaggle/working/runs_v2'\n"
    "os.makedirs(f'{work_root}/eda_local', exist_ok=True)\n"
    "os.makedirs(runs_v2, exist_ok=True)\n"
    "\n"
    "# Copier eda_local/ du dataset si présent\n"
    "import shutil\n"
    "src_eda = pathlib.Path(data_root) / 'eda_local'\n"
    "dst_eda = pathlib.Path(work_root) / 'eda_local'\n"
    "if src_eda.exists():\n"
    "    for f in src_eda.iterdir():\n"
    "        if not (dst_eda / f.name).exists():\n"
    "            shutil.copy(f, dst_eda / f.name)\n"
    "\n"
    "for d in ['/tmp/src/data','/tmp/src/models',\n"
    "          '/tmp/src/training','/tmp/src/evaluation']:\n"
    "    os.makedirs(d, exist_ok=True)\n"
    "sys.path += ['/tmp/src/data','/tmp/src/models',\n"
    "             '/tmp/src/training','/tmp/src/evaluation']\n"
    "print(f'data_root={data_root}')\n"
    "print(f'work_root={work_root}')"
),

# ── 2. Scripts ────────────────────────────────────────────────────────────
md("## 2. Écriture des scripts"),
code("%%writefile /tmp/src/data/preprocessing_v2.py\n"  + prep_v2_src),
code("%%writefile /tmp/src/data/patients.py\n"          + patients_src),
code("%%writefile /tmp/src/data/split_v2.py\n"          + split_v2_src),
code("%%writefile /tmp/src/models/cnn.py\n"             + cnn_src),
code("%%writefile /tmp/src/models/cnn_v2.py\n"          + cnn_v2_src),
code("%%writefile /tmp/src/models/transfer.py\n"        + transfer_src),
code("%%writefile /tmp/src/training/train_v2.py\n"      + train_v2_src),
code("%%writefile /tmp/src/evaluation/test_v2.py\n"     + test_v2_src),

# ── 3. Split ──────────────────────────────────────────────────────────────
md("## 3. Préparation du split v2"),
code(
    "split_path = f'{work_root}/eda_local/split_v2_PRIVATE.csv'\n"
    "if not os.path.exists(split_path):\n"
    "    print('Génération split v2 (~1 min)...')\n"
    "    orig = os.getcwd()\n"
    "    os.chdir(data_root)\n"
    "    if not os.path.exists(f'{work_root}/eda_local/patients_PRIVATE.csv'):\n"
    "        !python /tmp/src/data/patients.py\n"
    "    os.chdir(work_root)\n"
    "    !python /tmp/src/data/split_v2.py\n"
    "    os.chdir(orig)\n"
    "os.environ['SPLIT_CSV'] = split_path\n"
    "df = pd.read_csv(split_path, keep_default_na=False)\n"
    "print('Split v2 OK :', df.split.value_counts().to_dict())"
),

# ── 4. Entraînement 4 plis ────────────────────────────────────────────────
md("## 4. Entraînement 4 plis CNN v2\n\n"
   "> GPU T4 recommandé — ~30 min au total."),
code(
    "results_cnn_v2 = []\n"
    "for fold in range(4):\n"
    "    out = f'{runs_v2}/cnn_v2_fold{fold}'\n"
    "    pt  = pathlib.Path(out) / 'best.pt'\n"
    "    if pt.exists():\n"
    "        rep = json.loads(open(f'{out}/val_report.json').read())\n"
    "        results_cnn_v2.append(rep)\n"
    "        print(f'Pli {fold} déjà entraîné — macro-F1={rep[\"image_macro_f1\"]:.3f}')\n"
    "        continue\n"
    "    os.makedirs(out, exist_ok=True)\n"
    "    cmd = [\n"
    "        sys.executable, '/tmp/src/training/train_v2.py',\n"
    "        '--root', data_root, '--out', out,\n"
    "        '--model', 'scratch_v2', '--loss', 'focal',\n"
    "        '--class-weights', '--filter-w0',\n"
    "        '--fold', str(fold), '--epochs', '40', '--patience', '10',\n"
    "    ]\n"
    "    print(f'Pli {fold}...', end=' ', flush=True)\n"
    "    r = subprocess.run(cmd, text=True, capture_output=True,\n"
    "                       env={**os.environ,\n"
    "                            'PYTHONPATH': '/tmp/src/data:/tmp/src/models:/tmp/src/training'})\n"
    "    if r.returncode != 0:\n"
    "        print('ERREUR'); print(r.stderr[-1500:])\n"
    "        raise RuntimeError(f'Pli {fold} échoué')\n"
    "    rep = json.loads(open(f'{out}/val_report.json').read())\n"
    "    results_cnn_v2.append(rep)\n"
    "    print(f'macro-F1={rep[\"image_macro_f1\"]:.3f}')\n"
    "\n"
    "f1s = [r['image_macro_f1'] for r in results_cnn_v2]\n"
    "print(f'\\nMoyenne : {np.mean(f1s):.3f} ± {np.std(f1s):.3f}')\n"
    "os.environ['RUNS_V2'] = runs_v2"
),

# ── 5. Tableau comparatif ─────────────────────────────────────────────────
md("## 5. Tableau comparatif v1 vs v2"),
code(
    "cnn_v2_f1s = [r['image_macro_f1'] for r in results_cnn_v2]\n"
    "\n"
    "# Charger résultats transfer v2 si disponibles\n"
    "eff_f1s = ft_f1s = None\n"
    "for p in ['/kaggle/working/transfer_v2_results.json',\n"
    "          '/kaggle/input/datasets/ahmedboudriga/runs-cnn-v2/transfer_v2_results.json']:\n"
    "    if os.path.exists(p):\n"
    "        d = json.loads(open(p).read())\n"
    "        eff_f1s = [f['image_macro_f1'] for f in d['efficientnet']['folds']]\n"
    "        ft_f1s  = [f['image_macro_f1'] for f in d['resnet18_ft']['folds']]\n"
    "        break\n"
    "\n"
    "print('=' * 65)\n"
    "print(f'{\"Modèle\":<25} {\"V1 F1\":>8} {\"V2 F1\":>8} {\"Gain\":>8}')\n"
    "print('=' * 65)\n"
    "rows = [\n"
    "    ('CNN scratch',     0.249, np.mean(cnn_v2_f1s)),\n"
    "    ('ResNet18 gelé',   0.233, np.mean(eff_f1s) if eff_f1s else None),\n"
    "    ('ResNet18 ft',     0.226, np.mean(ft_f1s)  if ft_f1s  else None),\n"
    "]\n"
    "for name, v1, v2 in rows:\n"
    "    if v2 is not None:\n"
    "        print(f'{name:<25} {v1:>8.3f} {v2:>8.3f} {v2-v1:>+8.3f}')\n"
    "    else:\n"
    "        print(f'{name:<25} {v1:>8.3f} {\"N/A\":>8}')\n"
    "print('=' * 65)\n"
    "print(f'\\nModèle retenu : CNN scratch v2 (macro-F1 val = {np.mean(cnn_v2_f1s):.3f})')"
),

# ── 6. Test ───────────────────────────────────────────────────────────────
md("## 6. Évaluation sur le test v2\n\n"
   "> **Une seule fois.** Bloqué si `test_cnn_v2_ensemble.json` existe déjà."),
code(
    "out_json = '/kaggle/working/test_cnn_v2_ensemble.json'\n"
    "if os.path.exists(out_json):\n"
    "    print('Test déjà évalué :')\n"
    "    print(json.dumps(json.loads(open(out_json).read()), indent=2))\n"
    "else:\n"
    "    r = subprocess.run(\n"
    "        [sys.executable, '/tmp/src/evaluation/test_v2.py',\n"
    "         '--mode', 'test', '--root', data_root],\n"
    "        text=True, capture_output=True,\n"
    "        env={**os.environ,\n"
    "             'PYTHONPATH': '/tmp/src/data:/tmp/src/models:/tmp/src/evaluation',\n"
    "             'RUNS_V2':   runs_v2,\n"
    "             'SPLIT_CSV': split_path,\n"
    "             'OUT_JSON':  out_json}\n"
    "    )\n"
    "    print(r.stdout)\n"
    "    if r.returncode != 0:\n"
    "        print('STDERR:', r.stderr[-2000:])"
),

# ── 7. Comparaison test ───────────────────────────────────────────────────
md("## 7. Comparaison test v1 vs v2"),
code(
    "v1_test = {'image_accuracy': 0.188, 'image_macro_f1': 0.182,\n"
    "           'exam_macro_f1': 0.146}\n"
    "if os.path.exists(out_json):\n"
    "    v2_test = json.loads(open(out_json).read())\n"
    "    print(f'{\"Métrique\":<25} {\"V1\":>8} {\"V2\":>8} {\"Gain\":>8}')\n"
    "    print('-' * 55)\n"
    "    for k in ['image_accuracy', 'image_macro_f1', 'exam_macro_f1']:\n"
    "        v1v = v1_test[k]\n"
    "        v2v = v2_test.get(k, 0)\n"
    "        print(f'{k:<25} {v1v:>8.3f} {v2v:>8.3f} {v2v-v1v:>+8.3f}')\n"
    "else:\n"
    "    print('Test v2 pas encore évalué.')"
),

# ── 8. Téléchargement ─────────────────────────────────────────────────────
md("## 8. Téléchargement\n\n"
   "| Fichier | Destination locale |\n"
   "|---|---|\n"
   "| `test_cnn_v2_ensemble.json` | `results/v2/` |\n"
   "| `runs_v2.zip` | `runs/cv_v2/` |"),
code(
    "if os.path.exists(out_json):\n"
    "    print('test_cnn_v2_ensemble.json disponible dans Kaggle Output')\n"
    "\n"
    "# Zipper les runs pour archivage\n"
    "zip_out = '/kaggle/working/runs_v2_final'\n"
    "if not os.path.exists(zip_out + '.zip'):\n"
    "    shutil.make_archive(zip_out, 'zip', runs_v2)\n"
    "    print(f'runs_v2_final.zip créé dans Kaggle Output')"
),

]

nb = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "kernelspec": {"display_name": "Python 3",
                       "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"}
    },
    "cells": cells
}

out = REPO / "notebooks/09_optimisation_v2.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(f"Créé : {out}")
