import shutil
from pathlib import Path

import kagglehub

RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

path = Path(kagglehub.dataset_download("psparks/instacart-market-basket-analysis"))
print("Descargado en:", path)

for f in path.rglob("*.csv"):
    shutil.copy(f, RAW / f.name)
    print("copiado:", f.name)