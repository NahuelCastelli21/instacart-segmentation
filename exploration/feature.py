import duckdb

query_features = """
SELECT
    user_id,
    COUNT(*)                                 AS n_orders,
    median(days_since_prior_order)           AS median_days_between,
    AVG((days_since_prior_order = 30)::INT)  AS share_30plus
FROM 'data/raw/orders.csv'
WHERE eval_set = 'prior'
GROUP BY user_id
"""

df = duckdb.sql(query_features).df()
print(df.head())
print(df.describe().to_string())
print(df[["n_orders", "median_days_between", "share_30plus"]].corr())