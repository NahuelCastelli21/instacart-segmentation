import duckdb

query_basket_features = """
WITH basket AS (
    SELECT
        order_id,
        COUNT(*)       AS n_products,
        SUM(reordered) AS n_reordered
    FROM 'data/raw/order_products__prior.csv'
    GROUP BY order_id
)
SELECT
    o.user_id,
    AVG(b.n_products)                       AS avg_basket_size,
    SUM(b.n_reordered) / SUM(b.n_products)  AS reorder_ratio
FROM 'data/raw/orders.csv' AS o
JOIN basket AS b USING (order_id)
GROUP BY o.user_id
ORDER BY o.user_id
"""

df = duckdb.sql(query_basket_features).df()
print(df.head())
print(df.describe().to_string())