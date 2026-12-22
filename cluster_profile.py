import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_parquet("data/processed/features_v1.parquet")
cols = ["median_days_between", "avg_basket_size", "reorder_ratio"]
K = 5

for name, use_log in [("with_log", True), ("without_log", False)]:
    X = df[cols].copy()
    if use_log:
        X["avg_basket_size"] = np.log1p(X["avg_basket_size"])
    X_scaled = StandardScaler().fit_transform(X)

    labels = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(X_scaled)

    profile = (
        df.assign(cluster=labels)
        .groupby("cluster")
        .agg(
            n_users=("user_id", "count"),
            median_days_between=("median_days_between", "mean"),
            avg_basket_size=("avg_basket_size", "mean"),
            reorder_ratio=("reorder_ratio", "mean"),
            n_orders=("n_orders", "mean"),
        )
    )
    profile["pct_users"] = (100 * profile["n_users"] / len(df)).round(1)

    print(f"\n=== {name}, k={K} ===")
    print(profile.round(2).to_string())