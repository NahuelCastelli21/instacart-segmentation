from pathlib import Path

import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

print("=== raw files ===")
for p in sorted(Path("data/raw").glob("*.csv")):
    print(f"{p.name:30s} {p.stat().st_size / 1e6:8.1f} MB")

files = [
    "data/processed/features_v1.parquet",
    "data/processed/features_dept.parquet",
    "data/processed/embeddings_ae8.parquet",
]

for f in files:
    df = pd.read_parquet(f)
    size_mb = Path(f).stat().st_size / 1e6
    shape = f"{df.shape[0]:,} rows x {df.shape[1]} columns"
    print(f"\n=== {f}  ({shape}, {size_mb:.1f} MB) ===")
    print(df.head(5).round(3).to_string(index=False))