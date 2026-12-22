# Instacart Customer Segmentation

Segmenting 206,209 Instacart users (3.4M orders, 32M purchased products) and testing
whether the segments are actually **useful**, not just pretty.

## Questions

1. Which customer segments exist, and which algorithm describes them best?
2. Do deep-learning embeddings find better segments than classic features?
3. Which segmentation helps to predict who comes back late (30+ days)?

## Pipeline

```
raw CSV (714 MB) -> DuckDB SQL -> Parquet features (22 MB) -> models -> MLflow
```

| Table | Columns | Describes |
|---|---|---|
| `features_v1` | 6 | **How** users shop (rhythm, basket, reorders) |
| `features_dept` | 22 | **What** users buy (share per department) |
| `embeddings_ae8` | 9 | 8-number autoencoder summary of the department mix |

## Key findings

**1. Classic segmentation (K-Means, k=5).** Clustering on 3 features: median days between
orders, log basket size, reorder ratio. Chosen with silhouette, inertia and stability
(ARI 0.98 across seeds). Segments: loyal stockers (26%), frequent top-up (17%),
explorers (24%), occasional stock-up (19%), occasional light (14%).

**2. Model comparison (tracked in MLflow).**

| Model | Result |
|---|---|
| K-Means k=5 | silhouette 0.287, largest group 26%, ARI 0.98 |
| GMM k=5 | overlapping groups, one group with 40% of users |
| HDBSCAN | 49-61% noise: useful as a diagnostic, not as a full segmentation |

Customers behave like a **continuum**, not like clearly separated groups.

**3. Deep learning embeddings.** A PyTorch autoencoder (18 -> 32 -> 8 -> 32 -> 18) reaches
a validation MSE 4x lower than PCA(8). K-Means on the embeddings gives groups that
are almost unrelated to the classic ones (ARI 0.026): classic = **how** people shop,
embeddings = **what** they buy.

**4. Downstream test.** Target: does the user's last order (held out) come after 30+ days?
Features are built from prior orders only. Test AUC:

| Model | Features | AUC |
|---|---|---|
| Gradient boosting | behavior + departments + embeddings | 0.762 |
| Gradient boosting | behavior + departments | 0.762 |
| Gradient boosting | all behavior (5) | 0.754 |
| Gradient boosting | classic 3 | 0.728 |
| Logistic | raw classic + embeddings | 0.727 |
| Logistic | raw classic features (3) | 0.727 |
| Logistic | both segments | 0.690 |
| Logistic | classic segments (k=5) | 0.687 |
| Logistic | embedding segments (k=5) | 0.540 |

*Feature sets:* **classic 3** = median days between orders, basket size, reorder ratio.
**behavior (5)** = classic 3 + number of orders + share of 30+ day gaps.
**departments** = share of purchases in each of the 21 departments (produce, dairy, snacks...).
**segments** = the K-Means group label only, with no exact numbers.

## Charts

### Which input predicts a late return?
![Downstream AUC](reports/downstream_auc.png)

### The 5 classic segments
![Segment profile](reports/segments_profile.png)

### Classic segments vs embedding groups
![Classic vs embedding](reports/classic_vs_embedding.png)

### Model details
![K-Means with and without log](reports/kmeans_log_vs_nolog.png)
![HDBSCAN vs K-Means](reports/hdbscan_vs_kmeans.png)
![Autoencoder loss](reports/autoencoder_loss.png)

## Lessons

- **Better features beat a better model**: gradient boosting on the same 3 features added nothing; past lateness features added the most.
- **Segments are for humans, raw features are for prediction**: grouping loses information (0.687 vs 0.727).
- **Embeddings did not help prediction** (0.540 alone, +0.000 on top of departments), but they describe category preferences, which is useful for merchandising.
- Silhouette is not comparable across feature spaces, so a **downstream task** is the fair way to compare segmentations.



## How to run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python download_data.py
python build_features.py
python build_features_dept.py
python track_models.py
python autoencoder.py
python track_downstream.py
python make_readme_charts.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Stack

Python, DuckDB, pandas, scikit-learn, PyTorch, MLflow, Parquet.