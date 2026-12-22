import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(
    experiment_names=["instacart-segmentation"],
    filter_string="tags.stage = 'downstream'",
    order_by=["metrics.auc DESC"],
)
cols = ["params.model", "params.features", "metrics.auc"]
print(runs[cols].round(3).to_string(index=False))