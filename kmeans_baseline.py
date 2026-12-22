from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

df = pd.read_parquet("data/processed/features_v1.parquet")
cols = ["median_days_between", "avg_basket_size", "reorder_ratio"]
K_RANGE = range(2, 9)


def scaled(use_log):
    X = df[cols].copy()
    if use_log:
        X["avg_basket_size"] = np.log1p(X["avg_basket_size"])
    return StandardScaler().fit_transform(X)


rng = np.random.default_rng(42)
idx = rng.choice(len(df), size=20_000, replace=False)

results = []
for name, use_log in [("with_log", True), ("without_log", False)]:
    X = scaled(use_log)
    for k in K_RANGE:
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        sil = silhouette_score(X[idx], model.labels_[idx])
        results.append(
            {"version": name, "k": k, "inertia": model.inertia_, "silhouette": sil}
        )

res = pd.DataFrame(results)
print(res.round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, g in res.groupby("version"):
    axes[0].plot(g["k"], g["inertia"], marker="o", label=name)
    axes[1].plot(g["k"], g["silhouette"], marker="o", label=name)

axes[0].set_title("Inertia (look for the elbow)")
axes[1].set_title("Silhouette (higher is better)")
for ax in axes:
    ax.set_xlabel("k")
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
Path("reports").mkdir(exist_ok=True)
plt.savefig("reports/kmeans_log_vs_nolog.png", dpi=150)
plt.show()