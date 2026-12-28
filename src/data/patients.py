import re
from pathlib import Path
import pandas as pd

rx = re.compile(r"(ACR\d)_(\d+)([A-Za-z]?)_([A-Za-z]\d)_(\d+)\.jpg", re.I)
rows, bad = [], []
for p in sorted(Path("dataset2").glob("ACR*/*.jpg")):
    m = rx.fullmatch(p.name)
    if not m or m[1].upper() != p.parent.name:
        bad.append(p.name)
        continue
    rows.append(dict(path=str(p), cls=p.parent.name, num=int(m[2]),
                     suffix=m[3].upper(), seq=m[4].upper(), slice=int(m[5]),
                     patient=f"{p.parent.name}_{int(m[2])}"))
df = pd.DataFrame(rows)
df.to_csv("eda_local/patients_PRIVATE.csv", index=False)
print("Noms non reconnus :", len(bad))
print("Patientes supposées par classe :", df.groupby("cls").patient.nunique().to_dict())
n = df.groupby(["cls", "patient"]).size()
print("Images par patiente :\n", n.groupby("cls").describe()[["min", "50%", "max"]])
print("Suffixes :", df.suffix.replace("", "aucun").value_counts().to_dict())
print("Séquences :", df.seq.value_counts().to_dict())
nums = df.groupby("num").cls.nunique()
print("Numéros présents dans plusieurs classes :", int((nums > 1).sum()), "sur", len(nums))
