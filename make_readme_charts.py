import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

plt.rcParams.update(
    {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
)
BLUE, ORANGE = "#2a6fdb", "#e8833a"

base = pd.read_parquet("data/processed/features_v1.parquet")
emb = pd.read_parquet("data/processed/embeddings_ae8.parquet")
df = base.merge(emb, on="user_id")
emb_cols = [c for c in df.columns if c.startswith("emb_")]
classic3 = ["median_days_between", "avg_basket_size", "reorder_ratio"]

# Same recipe as before (same seed, so same segments)
X = df[classic3].copy()
X["avg_basket_size"] = np.log1p(X["avg_basket_size"])
C = StandardScaler().fit_transform(X)
Z = StandardScaler().fit_transform(df[emb_cols])
df["seg_c"] = KMeans(n_clusters=5, n_init=10, random_state=42).fit_predict(C)
df["seg_e"] = KMeans(n_clusters=5, n_init=10, random_state=42).fit_predict(Z)

profile = df.groupby("seg_c").agg(
    users=("user_id", "count"),
    days=("median_days_between", "mean"),
    basket=("avg_basket_size", "mean"),
    reorder=("reorder_ratio", "mean"),
)
profile["size_pct"] = profile["users"] / profile["users"].sum() * 100


def name_segment(row):
    if row["days"] > 17:
        return "Occasional stock-up" if row["basket"] >= 9 else "Occasional light"
    if row["reorder"] < 0.45:
        return "Explorers"
    return "Loyal stockers" if row["basket"] >= 9 else "Frequent top-up"


profile["name"] = profile.apply(name_segment, axis=1)
if profile["name"].nunique() < 5:  # safety: keep names unique
    profile["name"] = profile["name"] + " #" + profile.index.astype(str)
profile = profile.sort_values("size_pct", ascending=False)
print(profile.round(2).to_string())
names = profile["name"].to_dict()

# ---------- Chart 1: segment profile ----------
fig, axes = plt.subplots(1, 4, figsize=(15, 4.5), sharey=True)
panels = [
    ("size_pct", "Share of users (%)", "{:.0f}%"),
    ("days", "Days between orders", "{:.0f}"),
    ("basket", "Basket size (products)", "{:.1f}"),
    ("reorder", "Reorder ratio", "{:.2f}"),
]
for ax, (col, title, fmt) in zip(axes, panels):
    ax.barh(profile["name"], profile[col], color=BLUE, height=0.6)
    ax.set_title(title, fontsize=11)
    ax.invert_yaxis()
    for y, v in enumerate(profile[col]):
        ax.text(v, y, " " + fmt.format(v), va="center", fontsize=10)
    ax.set_xlim(0, profile[col].max() * 1.25)
fig.suptitle("Instacart: 5 customer segments (K-Means, classic features)", fontsize=13)
fig.tight_layout()
fig.savefig("reports/segments_profile.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------- Chart 2: downstream AUC (from MLflow) ----------
mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(
    experiment_names=["instacart-segmentation"],
    filter_string="tags.stage = 'downstream'",
)
runs = runs.sort_values("start_time", ascending=False).drop_duplicates(
    ["params.model", "params.features"]
)
runs = runs.sort_values("metrics.auc")
colors = [
    ORANGE if m == "gradient_boosting" else BLUE for m in runs["params.model"]
]
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.barh(runs["params.features"], runs["metrics.auc"], color=colors, height=0.6)
ax.axvline(0.5, color="gray", linestyle="--", linewidth=1)
ax.text(0.502, -0.75, "random guessing (0.5)", color="gray", fontsize=9)
for y, v in enumerate(runs["metrics.auc"]):
    ax.text(v + 0.003, y, f"{v:.3f}", va="center", fontsize=10)
ax.set_xlim(0.45, 0.80)
ax.set_xlabel("AUC (predicting a late return: last order after 30+ days)")
ax.set_title("What predicts who comes back late?", fontsize=13)
ax.legend(
    handles=[
        plt.Rectangle((0, 0), 1, 1, color=BLUE),
        plt.Rectangle((0, 0), 1, 1, color=ORANGE),
    ],
    labels=["Logistic regression", "Gradient boosting"],
    loc="lower right",
    frameon=False,
)
fig.tight_layout()
fig.savefig("reports/downstream_auc.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------- Chart 3: classic vs embedding segments ----------
ct = pd.crosstab(df["seg_c"], df["seg_e"], normalize="index") * 100
ct = ct.loc[profile.index]
fig, ax = plt.subplots(figsize=(8, 4.8))
im = ax.imshow(ct.to_numpy(), cmap="Blues", vmin=0)
ax.set_xticks(range(5))
ax.set_xticklabels([f"Embedding\ngroup {c}" for c in ct.columns])
ax.set_yticks(range(5))
ax.set_yticklabels([names[i] for i in ct.index])
for i in range(5):
    for j in range(5):
        v = ct.iloc[i, j]
        ax.text(j, i, f"{v:.0f}%", ha="center", va="center",
                color="white" if v > 40 else "black")
ax.set_title(
    "Classic segments vs embedding groups (ARI = 0.03)\n"
    "Every row looks alike: they describe different things",
    fontsize=11,
)
ax.spines[:].set_visible(False)
fig.tight_layout()
fig.savefig("reports/classic_vs_embedding.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("\nSaved: segments_profile.png, downstream_auc.png, classic_vs_embedding.png")