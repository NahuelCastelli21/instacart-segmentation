from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

df = pd.read_parquet("data/processed/features_v1.parquet")
cols = ["median_days_between", "avg_basket_size", "reorder_ratio"]

X = df[cols].copy()
X["avg_basket_size"] = np.log1p(X["avg_basket_size"])
X_scaled = StandardScaler().fit_transform(X)

SEEDS = [0, 1, 2, 3, 4]

print("k   mean_ARI  min_ARI")
for k in range(3, 7):
    runs = [
        KMeans(n_clusters=k, n_init=3, random_state=s).fit_predict(X_scaled)
        for s in SEEDS
    ]
    scores = [adjusted_rand_score(a, b) for a, b in combinations(runs, 2)]
    print(f"{k}   {np.mean(scores):.3f}     {np.min(scores):.3f}")