import mlflow
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("instacart-segmentation")

df = pd.read_parquet("data/processed/features_v1.parquet")
cols = ["median_days_between", "avg_basket_size", "reorder_ratio"]

X = df[cols].copy()
X["avg_basket_size"] = np.log1p(X["avg_basket_size"])
X_scaled = StandardScaler().fit_transform(X)

rng = np.random.default_rng(42)
idx = rng.choice(len(X_scaled), size=20_000, replace=False)


def largest_group_pct(labels):
    valid = labels[labels != -1]
    if len(valid) == 0:
        return 0.0
    return 100 * np.bincount(valid).max() / len(labels)


# K-Means, k = 3 to 6
for k in range(3, 7):
    with mlflow.start_run(run_name=f"kmeans_k{k}"):
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
        labels = model.labels_
        mlflow.log_params({"model": "kmeans", "k": k, "log_basket": True})
        mlflow.log_metrics(
            {
                "silhouette": silhouette_score(X_scaled[idx], labels[idx]),
                "inertia": model.inertia_,
                "largest_group_pct": largest_group_pct(labels),
            }
        )

# Gaussian Mixture, k = 5
with mlflow.start_run(run_name="gmm_k5"):
    gmm = GaussianMixture(n_components=5, n_init=2, random_state=42).fit(X_scaled)
    labels = gmm.predict(X_scaled)
    mlflow.log_params({"model": "gmm", "k": 5, "log_basket": True})
    mlflow.log_metrics(
        {
            "silhouette": silhouette_score(X_scaled[idx], labels[idx]),
            "bic": gmm.bic(X_scaled),
            "largest_group_pct": largest_group_pct(labels),
        }
    )

# HDBSCAN on a sample of 30,000 users
with mlflow.start_run(run_name="hdbscan_30k"):
    sub_idx = rng.choice(len(X_scaled), size=30_000, replace=False)
    sub = X_scaled[sub_idx]
    labels = HDBSCAN(min_cluster_size=300, min_samples=30).fit_predict(sub)
    mask = labels != -1
    n_clusters = len(set(labels[mask]))
    mlflow.log_params(
        {"model": "hdbscan", "min_cluster_size": 300, "min_samples": 30}
    )
    metrics = {
        "n_clusters": n_clusters,
        "noise_pct": 100 * (~mask).mean(),
        "largest_group_pct": largest_group_pct(labels),
    }
    if n_clusters >= 2:
        metrics["silhouette"] = silhouette_score(
            sub[mask], labels[mask], sample_size=10_000, random_state=42
        )
    mlflow.log_metrics(metrics)

print("Done: 7 runs logged in mlflow.db")