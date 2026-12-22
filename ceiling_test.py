import duckdb
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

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

sets = {
    "classic 3": classic3,
    "all behavior (5)": all_v1,
    "behavior + departments": all_v1 + dept_cols,
    "behavior + departments + embeddings": all_v1 + dept_cols + emb_cols,
}

y = df["late"].to_numpy()
idx_train, idx_test = train_test_split(
    range(len(df)), test_size=0.3, random_state=42, stratify=y
)

rows = []
for name, cols in sets.items():
    X = df[cols].to_numpy()
    model = HistGradientBoostingClassifier(random_state=42)
    model.fit(X[idx_train], y[idx_train])
    auc = roc_auc_score(y[idx_test], model.predict_proba(X[idx_test])[:, 1])
    rows.append({"features": name, "n_cols": len(cols), "AUC": round(auc, 3)})
    print(f"done: {name} -> {auc:.3f}")

print("\nbaseline (no information): AUC = 0.500")
print("logistic on classic 3 (previous test): AUC = 0.727")
print(pd.DataFrame(rows).to_string(index=False))