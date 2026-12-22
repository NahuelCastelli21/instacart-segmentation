import duckdb
import mlflow
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("instacart-segmentation")

base = pd.read_parquet("data/processed/features_v1.parquet")
dept = pd.read_parquet("data/processed/features_dept.parquet")
emb = pd.read_parquet("data/processed/embeddings_ae8.parquet")

last = duckdb.sql(
    """
    SELECT user_id, days_since_prior_order AS last_gap
    FROM 'data/raw/orders.csv'
    WHERE eval_set IN ('train', 'test')
    """
).df()
last["late"] = (last["last_gap"] >= 30).astype(int)

df = base.merge(dept, on="user_id").merge(emb, on="user_id").merge(
    last[["user_id", "late"]], on="user_id"
)

classic3 = ["median_days_between", "avg_basket_size", "reorder_ratio"]
all_v1 = ["n_orders", "median_days_between", "share_30plus",
          "avg_basket_size", "reorder_ratio"]
dept_cols = [c for c in df.columns if c.startswith("dept_")]
emb_cols = [c for c in df.columns if c.startswith("emb_")]
K = 5

# Segmentations (the target is never used)
classic = df[classic3].copy()
classic["avg_basket_size"] = np.log1p(classic["avg_basket_size"])
C = StandardScaler().fit_transform(classic)
Z = StandardScaler().fit_transform(df[emb_cols])
seg_classic = pd.get_dummies(
    KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(C), prefix="c"
).astype(float)
seg_emb = pd.get_dummies(
    KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(Z), prefix="e"
).astype(float)

y = df["late"].to_numpy()
idx_train, idx_test = train_test_split(
    np.arange(len(df)), test_size=0.3, random_state=42, stratify=y
)

tests = [
    ("logistic", "classic segments (k=5)", seg_classic.to_numpy()),
    ("logistic", "embedding segments (k=5)", seg_emb.to_numpy()),
    ("logistic", "both segments", np.hstack([seg_classic, seg_emb])),
    ("logistic", "raw classic features (3)", C),
    ("logistic", "raw classic + embeddings (11)", np.hstack([C, Z])),
    ("gradient_boosting", "classic 3", df[classic3].to_numpy()),
    ("gradient_boosting", "all behavior (5)", df[all_v1].to_numpy()),
    ("gradient_boosting", "behavior + departments", df[all_v1 + dept_cols].to_numpy()),
    ("gradient_boosting", "behavior + departments + embeddings",
     df[all_v1 + dept_cols + emb_cols].to_numpy()),
]

for model_name, feats, X in tests:
    if model_name == "logistic":
        model = LogisticRegression(max_iter=1000)
    else:
        model = HistGradientBoostingClassifier(random_state=42)
    model.fit(X[idx_train], y[idx_train])
    auc = roc_auc_score(y[idx_test], model.predict_proba(X[idx_test])[:, 1])

    with mlflow.start_run(run_name=f"downstream | {model_name} | {feats}"):
        mlflow.set_tag("stage", "downstream")
        mlflow.log_param("model", model_name)
        mlflow.log_param("features", feats)
        mlflow.log_param("n_cols", X.shape[1])
        mlflow.log_param("target", "last order gap >= 30 days")
        mlflow.log_metric("auc", auc)
        mlflow.log_metric("late_rate", float(y.mean()))
    print(f"logged: {model_name:18s} | {feats:38s} | AUC {auc:.3f}")

print("\nDone: 9 downstream runs logged in mlflow.db")