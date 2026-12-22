from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_parquet("data/processed/features_v1.parquet")
cols = ["median_days_between", "avg_basket_size", "reorder_ratio"]

sample = df.sample(n=30_000, random_state=42).reset_index(drop=True)

X = sample[cols].copy()
X["avg_basket_size"] = np.log1p(X["avg_basket_size"])
X_scaled = StandardScaler().fit_transform(X)

hdb_labels = HDBSCAN(min_cluster_size=300, min_samples=30).fit_predict(X_scaled)
km_labels = KMeans(n_clusters=5, n_init=10, random_state=42).fit_predict(X_scaled)

rng = np.random.default_rng(0)
# small jitter, only to see overlapping points
x = sample["median_days_between"] + rng.uniform(-0.4, 0.4, len(sample))
y = sample["reorder_ratio"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True, sharey=True)

noise = hdb_labels == -1
axes[0].scatter(x[noise], y[noise], s=4, c="lightgray", alpha=0.5, label="noise")
for c in sorted(set(hdb_labels) - {-1}):
    m = hdb_labels == c
    axes[0].scatter(x[m], y[m], s=4, alpha=0.6, label=f"cluster {c}")
axes[0].set_title(f"HDBSCAN (noise {noise.mean():.0%})")

for c in range(5):
    m = km_labels == c
    axes[1].scatter(x[m], y[m], s=4, alpha=0.6, label=f"group {c}")
axes[1].set_title("K-Means (k=5)")

for ax in axes:
    ax.set_xlabel("median_days_between (days)")
    ax.legend(markerscale=4)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("reorder_ratio")

plt.tight_layout()
Path("reports").mkdir(exist_ok=True)
plt.savefig("reports/hdbscan_vs_kmeans.png", dpi=150)
plt.show()