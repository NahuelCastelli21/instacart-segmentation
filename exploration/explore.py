import duckdb

query_user_stats = """
with per_user as (
    select user_id, count(*) as n_orders
    FROM 'data/raw/orders.csv'
    group by user_id
)

select count(*) as n_users,
    avg(n_orders) as avg_n_orders,
    median(n_orders) as median_n_orders,
    QUANTILE_CONT(n_orders, 0.9) as q90_n_orders
from per_user
"""

query_days = """
SELECT days_since_prior_order, COUNT(*) AS n_orders
FROM 'data/raw/orders.csv'
GROUP BY days_since_prior_order
ORDER BY days_since_prior_order DESC
LIMIT 35
"""

query_basket = """
WITH basket AS (
    SELECT order_id, COUNT(*) AS n_products
    FROM 'data/raw/order_products__prior.csv'
    GROUP BY order_id
)
SELECT
    COUNT(*)         AS n_orders,
    AVG(n_products)  AS mean_products,
    median(n_products) AS median_products
FROM basket
"""


query_eval = """
SELECT eval_set, COUNT(*) AS n_orders
FROM 'data/raw/orders.csv'
GROUP BY eval_set
ORDER BY n_orders DESC
"""

print(duckdb.sql(query_eval).df())
