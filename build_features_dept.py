from pathlib import Path

import duckdb

Path("data/processed").mkdir(parents=True, exist_ok=True)

query = """
WITH user_dept AS (
    SELECT o.user_id, d.department, COUNT(*) AS n
    FROM 'data/raw/order_products__prior.csv' AS op
    JOIN 'data/raw/orders.csv' AS o USING (order_id)
    JOIN 'data/raw/products.csv' AS p USING (product_id)
    JOIN 'data/raw/departments.csv' AS d USING (department_id)
    GROUP BY o.user_id, d.department
)
SELECT
    user_id,
    department,
    n * 1.0 / SUM(n) OVER (PARTITION BY user_id) AS share
FROM user_dept
"""

long_df = duckdb.sql(query).df()

wide = long_df.pivot(index="user_id", columns="department", values="share").fillna(0)
wide.columns = [f"dept_{c.replace(' ', '_')}" for c in wide.columns]
wide = wide.reset_index()
wide.to_parquet("data/processed/features_dept.parquet", index=False)

print(wide.shape)
print(
    wide.drop(columns="user_id").mean().sort_values(ascending=False).round(3).to_string()
)