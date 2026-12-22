import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(experiment_names=["instacart-segmentation"])

cols = {
    "tags.mlflow.runName": "run",
    "metrics.silhouette": "silhouette",
    "metrics.largest_group_pct": "largest_group_pct",
    "metrics.inertia": "inertia",
    "metrics.bic": "bic",
    "metrics.noise_pct": "noise_pct",
}

table = runs[list(cols)].rename(columns=cols).sort_values("run")
print(table.round(3).to_string(index=False))