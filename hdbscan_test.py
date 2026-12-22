import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import StandardScaler

df = pd.read_parquet("data/processed/features_v1.parquet")
cols = ["median_days_between", "avg_basket_size", "reorder_ratio"]

sample = df.sample(n=200_000, random_state=42).reset_index(drop=True)

X = sample[cols].copy()
X["avg_basket_size"] = np.log1p(X["avg_basket_size"])
X_scaled = StandardScaler().fit_transform(X)

model = HDBSCAN(min_cluster_size=500, min_samples=50)
labels = model.fit_predict(X_scaled)

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
noise_pct = 100 * (labels == -1).mean()
print(f"clusters found: {n_clusters}")
print(f"noise: {noise_pct:.1f}%")

profile = (
    sample.assign(cluster=labels)
    .groupby("cluster")
    .agg(
        n_users=("user_id", "count"),
        median_days_between=("median_days_between", "mean"),
        avg_basket_size=("avg_basket_size", "mean"),
        reorder_ratio=("reorder_ratio", "mean"),
        n_orders=("n_orders", "mean"),
    )
)
profile["pct_users"] = (100 * profile["n_users"] / len(sample)).round(1)
print(profile.round(2).to_string())