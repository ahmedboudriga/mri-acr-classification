"""Génère notebooks/08_transfer_v2_kaggle.ipynb — version Kaggle."""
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
   "**Version Kaggle** — données uploadées comme dataset privé Kaggle.\n\n"
   "**Avant de lancer :**\n"
   "1. Uploader `projet_data.zip` comme dataset Kaggle privé nommé `projet-irm`\n"
   "2. L'ajouter à ce notebook via *Add data* → *Your datasets*\n"
   "3. Activer le GPU : *Settings → Accelerator → GPU T4*\n\n"
   "Le zip sera disponible dans `/kaggle/input/projet-irm/`"),

md("## 1. Environnement"),
code(
    "import os, sys, pathlib, subprocess\n"
    "\n"
    "# Sur Kaggle : /kaggle/input/ = lecture seule, /kaggle/working/ = écriture\n"
    "\n"
    "# 1. Trouver data_root = là où dataset2/ se trouve (lecture seule)\n"
    "data_root = None\n"
    "for root, dirs, files in os.walk('/kaggle/input'):\n"
    "    if 'dataset2' in dirs:\n"
    "        data_root = root\n"
    "        break\n"
    "\n"
    "if data_root is None:\n"
    "    raise RuntimeError('dataset2/ introuvable dans /kaggle/input/')\n"
    "print('data_root (lecture) :', data_root)\n"
    "\n"
    "# 2. work_root = dossier d'écriture dans /kaggle/working/\n"
    "work_root = '/kaggle/working/projet'\n"
    "os.makedirs(f'{work_root}/eda_local', exist_ok=True)\n"
    "\n"
    "# Copier eda_local/ existant si présent dans le dataset\n"
    "src_eda = pathlib.Path(data_root) / 'eda_local'\n"
    "dst_eda = pathlib.Path(work_root) / 'eda_local'\n"
    "if src_eda.exists():\n"
    "    import shutil\n"
    "    for f in src_eda.iterdir():\n"
    "        shutil.copy(f, dst_eda / f.name)\n"
    "    print('eda_local/ copié dans work_root')\n"
    "\n"
    "# 3. Préparer les dossiers src/\n"
    "for d in ['/kaggle/working/src/data',\n"
    "          '/kaggle/working/src/models',\n"
    "          '/kaggle/working/src/training']:\n"
    "    os.makedirs(d, exist_ok=True)\n"
    "sys.path += ['/kaggle/working/src/data',\n"
    "             '/kaggle/working/src/models',\n"
    "             '/kaggle/working/src/training']\n"
    "\n"
    "print('data_root  :', data_root)\n"
    "print('work_root  :', work_root)\n"
    "print('eda_local/ :', os.listdir(f'{work_root}/eda_local'))"
),

md("## 2. Écriture des scripts"),
code("%%writefile /kaggle/working/src/data/preprocessing_v2.py\n"  + prep_v2_src),
code("%%writefile /kaggle/working/src/data/patients.py\n"          + patients_src),
code("%%writefile /kaggle/working/src/data/split_v2.py\n"          + split_v2_src),
code("%%writefile /kaggle/working/src/models/cnn.py\n"             + cnn_src),
code("%%writefile /kaggle/working/src/models/cnn_v2.py\n"          + cnn_v2_src),
code("%%writefile /kaggle/working/src/models/transfer.py\n"        + transfer_src),
code("%%writefile /kaggle/working/src/training/train_v2.py\n"      + train_v2_src),

md("## 3. Split v2"),
code(
    "import pandas as pd\n"
    "\n"
    "# Tout s'écrit dans work_root/eda_local/\n"
    "os.chdir(work_root)\n"
    "split_path = 'eda_local/split_v2_PRIVATE.csv'\n"
    "\n"
    "if not os.path.exists(split_path):\n"
    "    print('Régénération split v2...')\n"
    "    if not os.path.exists('eda_local/patients_PRIVATE.csv'):\n"
    "        print('  génération patients_PRIVATE.csv...')\n"
    "        # patients.py lit dataset2/ en chemin relatif → on pointe vers data_root\n"
    "        os.chdir(data_root)\n"
    "        os.makedirs(f'{work_root}/eda_local', exist_ok=True)\n"
    "        # Modifier temporairement le chemin de sortie\n"
    "        import re\n"
    "        pat_src = open('/kaggle/working/src/data/patients.py').read()\n"
    "        pat_src = pat_src.replace(\n"
    "            '\"eda_local/patients_PRIVATE.csv\"',\n"
    "            f'\"{work_root}/eda_local/patients_PRIVATE.csv\"')\n"
    "        open('/kaggle/working/src/data/patients_kaggle.py','w').write(pat_src)\n"
    "        !python /kaggle/working/src/data/patients_kaggle.py\n"
    "        os.chdir(work_root)\n"
    "    print('  génération split_v2_PRIVATE.csv (~1 min)...')\n"
    "    !python /kaggle/working/src/data/split_v2.py\n"
    "\n"
    "df = pd.read_csv(split_path, keep_default_na=False)\n"
    "print('Split v2 :', df.split.value_counts().to_dict())\n"
    "print(pd.crosstab(df.split, df.cls).reindex(['train','val','test']))"
),

md("## 4. Approche 2 v2 — EfficientNet-B0 gelé (4 plis)"),
code(
    "import json, numpy as np\n"
    "\n"
    "RUNS    = '/kaggle/working/runs'\n"
    "SCRIPTS = '/kaggle/working/src/training/train_v2.py'\n"
    "\n"
    "def train_folds(model_name, loss, extra_args, label):\n"
    "    results = []\n"
    "    for fold in range(4):\n"
    "        out = f'{RUNS}/{model_name}_fold{fold}'\n"
    "        os.makedirs(out, exist_ok=True)\n"
    "        cmd = [\n"
    "            sys.executable, SCRIPTS,\n"
    "            '--root', data_root,   # data_root pour lire les images\n"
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
    "        # Passer le split depuis work_root\n"
    "        os.environ['SPLIT_CSV'] = f'{work_root}/eda_local/split_v2_PRIVATE.csv'\n"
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
    "cnn_v2_f1s = [0.233, 0.307, 0.202, 0.204]\n"
    "eff_f1s    = [r['image_macro_f1'] for r in results_eff]\n"
    "ft_f1s     = [r['image_macro_f1'] for r in results_ft]\n"
    "\n"
    "print('=== Comparaison macro-F1 validation ===')\n"
    "print(f'V1 CNN scratch       : 0.249 ± 0.029')\n"
    "print(f'V1 ResNet18 gelé     : 0.233 ± 0.048')\n"
    "print(f'V1 ResNet18 ft       : 0.226 ± 0.028')\n"
    "print()\n"
    "print(f'V2 CNN scratch       : {np.mean(cnn_v2_f1s):.3f} ± {np.std(cnn_v2_f1s):.3f}')\n"
    "print(f'V2 EfficientNet-B0   : {np.mean(eff_f1s):.3f} ± {np.std(eff_f1s):.3f}')\n"
    "print(f'V2 ResNet18 ft       : {np.mean(ft_f1s):.3f} ± {np.std(ft_f1s):.3f}')"
),

md("## 7. Sauvegarde des résultats\n\n"
   "Sur Kaggle, les fichiers dans `/kaggle/working/` sont téléchargeables\n"
   "directement depuis l'interface (*Output* → télécharger).\n\n"
   "| Fichier | Destination locale |\n"
   "|---|---|\n"
   "| `transfer_v2_results.json` | `results/v2/` |\n"
   "| `runs_transfer_v2.zip` | Extraire dans `runs/cv_v2/` |"),
code(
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
    "out_json = '/kaggle/working/transfer_v2_results.json'\n"
    "with open(out_json, 'w') as f:\n"
    "    json.dump(summary, f, indent=2)\n"
    "print('Sauvegardé :', out_json)\n"
    "\n"
    "zip_out = '/kaggle/working/runs_transfer_v2'\n"
    "shutil.make_archive(zip_out, 'zip', RUNS)\n"
    "print('Sauvegardé :', zip_out + '.zip')\n"
    "print('\\nTélécharger depuis : Kaggle → Output → ces deux fichiers')"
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

out = REPO / "notebooks/08_transfer_v2_kaggle.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(f"Créé : {out}")
