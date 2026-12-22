from pathlib import Path

import duckdb

Path("data/processed").mkdir(parents=True, exist_ok=True)

query = """
WITH basket AS (
    SELECT order_id, COUNT(*) AS n_products, SUM(reordered) AS n_reordered
    FROM 'data/raw/order_products__prior.csv'
    GROUP BY order_id
),
user_orders AS (
    SELECT
        user_id,
        COUNT(*)                                 AS n_orders,
        MEDIAN(days_since_prior_order)           AS median_days_between,
        AVG((days_since_prior_order = 30)::INT)  AS share_30plus
    FROM 'data/raw/orders.csv'
    WHERE eval_set = 'prior'
    GROUP BY user_id
),
user_basket AS (
    SELECT
        o.user_id,
        AVG(b.n_products)                       AS avg_basket_size,
        SUM(b.n_reordered) / SUM(b.n_products)  AS reorder_ratio
    FROM 'data/raw/orders.csv' AS o
    JOIN basket AS b USING (order_id)
    GROUP BY o.user_id
)
SELECT *
FROM user_orders
JOIN user_basket USING (user_id)
ORDER BY user_id
"""

df = duckdb.sql(query).df()
df.to_parquet("data/processed/features_v1.parquet", index=False)

print(df.shape)
print(df.drop(columns="user_id").corr().round(2).to_string())