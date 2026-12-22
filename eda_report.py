from pathlib import Path

import duckdb
from ydata_profiling import ProfileReport

RAW = Path("data/raw")
OUT = Path("reports")
OUT.mkdir(exist_ok=True)

SAMPLE_ROWS = 300_000

for csv in sorted(RAW.glob("*.csv")):
    src = f"'{csv.as_posix()}'"
    n_rows = duckdb.sql(f"SELECT COUNT(*) FROM {src}").fetchall()[0][0]
    
    if n_rows > SAMPLE_ROWS:
        df = duckdb.sql(f"SELECT * FROM {src} USING SAMPLE {SAMPLE_ROWS} ROWS").df()
    else:
        df = duckdb.sql(f"SELECT * FROM {src}").df()

    print(f"{csv.name}: {n_rows:,} rows in total, profiling {len(df):,}")
    ProfileReport(df, title=csv.stem, minimal=True).to_file(OUT / f"{csv.stem}.html")
