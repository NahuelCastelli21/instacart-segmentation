import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

df = pd.read_parquet("data/processed/features_v1.parquet")
cols = ["median_days_between", "avg_basket_size", "reorder_ratio"]

X = df[cols].copy()
X["avg_basket_size"] = np.log1p(X["avg_basket_size"])
X_scaled = StandardScaler().fit_transform(X)

# 1) BIC for several k (lower is better)
print("k   BIC")
for k in range(3, 8):
    gmm = GaussianMixture(n_components=k, n_init=2, random_state=42).fit(X_scaled)
    print(f"{k}   {gmm.bic(X_scaled):,.0f}")

# 2) GMM vs K-Means with k=5
K = 5
gmm = GaussianMixture(n_components=K, n_init=2, random_state=42).fit(X_scaled)
gmm_labels = gmm.predict(X_scaled)
km_labels = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(X_scaled)
print(f"\nARI GMM vs K-Means (k={K}): {adjusted_rand_score(km_labels, gmm_labels):.3f}")

# 3) Profile of the GMM groups
profile = (
    df.assign(cluster=gmm_labels)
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
print(f"\n=== GMM, k={K} ===")
print(profile.sort_values("n_users", ascending=False).round(2).to_string())