import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

emb = pd.read_parquet("data/processed/embeddings_ae8.parquet")
dept = pd.read_parquet("data/processed/features_dept.parquet")
base = pd.read_parquet("data/processed/features_v1.parquet")

df = base.merge(dept, on="user_id").merge(emb, on="user_id")
emb_cols = [c for c in df.columns if c.startswith("emb_")]
dept_cols = [c for c in df.columns if c.startswith("dept_")]

K = 5

# 1) K-Means on the embeddings
Z = StandardScaler().fit_transform(df[emb_cols])
df["cluster_emb"] = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(Z)

rng = np.random.default_rng(42)
idx = rng.choice(len(Z), size=20_000, replace=False)
sil = silhouette_score(Z[idx], df["cluster_emb"].to_numpy()[idx])

# 2) K-Means on the 3 classic features, to compare
classic = df[["median_days_between", "avg_basket_size", "reorder_ratio"]].copy()
classic["avg_basket_size"] = np.log1p(classic["avg_basket_size"])
C = StandardScaler().fit_transform(classic)
df["cluster_classic"] = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(C)

ari = adjusted_rand_score(df["cluster_emb"], df["cluster_classic"])
print(f"silhouette (embeddings, sample): {sil:.3f}")
print(f"ARI embeddings vs classic: {ari:.3f}")

# 3) Behavior profile of each group
profile = df.groupby("cluster_emb").agg(
    n_users=("user_id", "count"),
    median_days_between=("median_days_between", "mean"),
    avg_basket_size=("avg_basket_size", "mean"),
    reorder_ratio=("reorder_ratio", "mean"),
    n_orders=("n_orders", "mean"),
)
profile["pct_users"] = (100 * profile["n_users"] / len(df)).round(1)
print("\n=== Profile (embedding groups) ===")
print(profile.sort_values("n_users", ascending=False).round(2).to_string())

# 4) What does each group buy? Top 3 departments by lift
overall = df[dept_cols].mean()
by_cluster = df.groupby("cluster_emb")[dept_cols].mean()
lift = by_cluster / overall

print("\n=== Top 3 departments by lift (vs the average user) ===")
for c, row in lift.iterrows():
    top = row.sort_values(ascending=False).head(3)
    text = ", ".join(
        f"{name.replace('dept_', '')} x{value:.1f}" for name, value in top.items()
    )
    print(f"group {c}: {text}")