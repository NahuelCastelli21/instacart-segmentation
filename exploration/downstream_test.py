import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

emb = pd.read_parquet("data/processed/embeddings_ae8.parquet")
base = pd.read_parquet("data/processed/features_v1.parquet")
df = base.merge(emb, on="user_id")

# Target: did the last order (kept aside) come after 30+ days?
last = duckdb.sql(
    """
    SELECT user_id, days_since_prior_order AS last_gap
    FROM 'data/raw/orders.csv'
    WHERE eval_set IN ('train', 'test')
    """
).df()
last["late"] = (last["last_gap"] >= 30).astype(int)
df = df.merge(last[["user_id", "late"]], on="user_id")
print(f"users: {len(df):,}   late rate: {df['late'].mean():.1%}")

emb_cols = [c for c in df.columns if c.startswith("emb_")]
classic_cols = ["median_days_between", "avg_basket_size", "reorder_ratio"]
K = 5

# Segmentations (same recipe as before; the target is never used)
classic = df[classic_cols].copy()
classic["avg_basket_size"] = np.log1p(classic["avg_basket_size"])
C = StandardScaler().fit_transform(classic)
Z = StandardScaler().fit_transform(df[emb_cols])
df["seg_classic"] = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(C)
df["seg_emb"] = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(Z)

seg_classic = pd.get_dummies(df["seg_classic"], prefix="c").astype(float)
seg_emb = pd.get_dummies(df["seg_emb"], prefix="e").astype(float)

candidates = {
    "classic segments (k=5)": seg_classic.to_numpy(),
    "embedding segments (k=5)": seg_emb.to_numpy(),
    "both segments": np.hstack([seg_classic, seg_emb]),
    "raw classic features (3)": C,
    "raw classic + embeddings (11)": np.hstack([C, Z]),
}

y = df["late"].to_numpy()
idx_train, idx_test = train_test_split(
    np.arange(len(df)), test_size=0.3, random_state=42, stratify=y
)

rows = []
for name, X in candidates.items():
    model = LogisticRegression(max_iter=1000).fit(X[idx_train], y[idx_train])
    auc = roc_auc_score(y[idx_test], model.predict_proba(X[idx_test])[:, 1])
    rows.append({"input": name, "AUC": round(auc, 3)})

print("\nbaseline (no information): AUC = 0.500")
print(pd.DataFrame(rows).sort_values("AUC", ascending=False).to_string(index=False))