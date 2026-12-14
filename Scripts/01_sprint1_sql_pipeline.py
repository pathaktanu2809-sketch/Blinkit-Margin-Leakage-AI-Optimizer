import os
import sqlite3
import pandas as pd

# 1. Automatically resolve paths based on your exact folder layout
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.path.join(BASE_DIR, "akxiit_blinkit-sales-dataset")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
SQL_FILE_PATH = os.path.join(BASE_DIR, "sql", "01_margin_leakage_queries.sql")
DB_PATH = os.path.join(PROCESSED_DIR, "blinkit_analytics.db")

os.makedirs(PROCESSED_DIR, exist_ok=True)

print(f"[INFO] Reading raw files from: {RAW_DATA_DIR}")

# 2. Build the local SQLite Relational Database
conn = sqlite3.connect(DB_PATH)

csv_tables = {
    "blinkit_customer_feedback": "blinkit_customer_feedback.csv",
    "blinkit_customers": "blinkit_customers.csv",
    "blinkit_delivery_performance": "blinkit_delivery_performance.csv",
    "blinkit_inventory": "blinkit_inventory.csv",
    "blinkit_inventoryNew": "blinkit_inventoryNew.csv",
    "blinkit_marketing_performance": "blinkit_marketing_performance.csv",
    "blinkit_order_items": "blinkit_order_items.csv",
    "blinkit_orders": "blinkit_orders.csv",
    "blinkit_products": "blinkit_products.csv",
}

for table_name, file_name in csv_tables.items():
    csv_path = os.path.join(RAW_DATA_DIR, file_name)
    df = pd.read_csv(csv_path)
    df.to_sql(table_name, conn, if_exists="replace", index=False)
    print(f"  -> Loaded table '{table_name}' ({len(df):,} rows)")

# Load Category_Icons.xlsx
icons_path = os.path.join(RAW_DATA_DIR, "Category_Icons.xlsx")
icons_df = pd.read_excel(icons_path, sheet_name="Sheet1")
icons_df.to_sql("category_icons", conn, if_exists="replace", index=False)
print(f"  -> Loaded table 'category_icons' ({len(icons_df):,} rows)")

# 3. Read & Execute all 5 SQL queries from sql/01_margin_leakage_queries.sql
with open(SQL_FILE_PATH, "r", encoding="utf-8") as f:
    raw_sql = f.read()

# Split statements by semicolon and ignore comment-only blocks
queries = [q.strip() for q in raw_sql.split(";") if q.strip() and not all(line.strip().startswith("--") or not line.strip() for line in q.strip().splitlines())]

output_names = [
    "sql_q1_category_waterfall.csv",
    "sql_q2_bleeder_skus.csv",
    "sql_q3_customer_churn_cohorts.csv",
    "sql_q4_delivery_sla_audit.csv",
    "sql_q5_marketing_roas_poas.csv",
]

print("\n[INFO] Executing Sprint 1 SQL Queries & Exporting Results...")
for idx, (query, out_csv) in enumerate(zip(queries, output_names), start=1):
    result_df = pd.read_sql_query(query, conn)
    out_path = os.path.join(PROCESSED_DIR, out_csv)
    result_df.to_csv(out_path, index=False)
    print(f"\n=== QUERY {idx} OUTPUT ({out_csv}) ===")
    print(result_df.to_string(index=False))

conn.close()
print(f"\n[SUCCESS] Sprint 1 complete! Database saved at: {DB_PATH}")
