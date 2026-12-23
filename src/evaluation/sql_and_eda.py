import sqlite3
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DB_PATH = Path("data/warehouse.db")
FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

conn = sqlite3.connect(DB_PATH)

# 1. Overall SLA Breach Rate
q_overall = """
SELECT
    is_late,
    COUNT(*) AS order_count,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM gold_orders_sla), 2) AS pct
FROM gold_orders_sla
GROUP BY is_late;
"""
print("--- 1. Overall SLA Breach Breakdown ---")
print(pd.read_sql_query(q_overall, conn), "\n")

# 2. Same-State vs Cross-State Delay Rate
q_state = """
SELECT
    CASE WHEN same_state = 1 THEN 'Same State' ELSE 'Cross State' END AS route_type,
    COUNT(*) AS total_orders,
    SUM(is_late) AS late_orders,
    ROUND(SUM(is_late) * 100.0 / COUNT(*), 2) AS late_rate_pct
FROM gold_orders_sla
GROUP BY same_state
ORDER BY late_rate_pct DESC;
"""
df_route = pd.read_sql_query(q_state, conn)
print("--- 2. Late Rate: Same State vs Cross State ---")
print(df_route, "\n")

# 3. Top 10 Worst Customer States (min 500 orders)
q_top_states = """
SELECT
    customer_state,
    COUNT(*) AS total_orders,
    SUM(is_late) AS late_orders,
    ROUND(SUM(is_late) * 100.0 / COUNT(*), 2) AS late_rate_pct
FROM gold_orders_sla
GROUP BY customer_state
HAVING COUNT(*) >= 500
ORDER BY late_rate_pct DESC
LIMIT 10;
"""
df_states = pd.read_sql_query(q_top_states, conn)
print("--- 3. Top 10 Highest Late-Rate Customer States (n >= 500) ---")
print(df_states, "\n")

# 4. Monthly Late Rate Trend
q_month = """
SELECT
    purchase_month,
    COUNT(*) AS total_orders,
    ROUND(SUM(is_late) * 100.0 / COUNT(*), 2) AS late_rate_pct
FROM gold_orders_sla
GROUP BY purchase_month
ORDER BY purchase_month;
"""
df_month = pd.read_sql_query(q_month, conn)
print("--- 4. Late Rate by Purchase Month ---")
print(df_month, "\n")

# Save clean plots for GitHub README
sns.set_theme(style="whitegrid")

# Plot 1: Late Rate by Route Type
plt.figure(figsize=(6, 4))
sns.barplot(data=df_route, x="route_type", y="late_rate_pct", hue="route_type", palette="Set2", legend=False)
plt.title("Late Delivery Rate: Same-State vs Cross-State")
plt.ylabel("Late Delivery Rate (%)")
plt.xlabel("")
plt.tight_layout()
plt.savefig(FIG_DIR / "late_rate_by_route.png", dpi=150)
plt.close()

# Plot 2: Top 10 Customer States by Late Rate
plt.figure(figsize=(8, 4.5))
sns.barplot(data=df_states, x="customer_state", y="late_rate_pct", hue="customer_state", palette="Reds_r", legend=False)
plt.title("Top 10 Customer States by SLA Breach Rate (n >= 500)")
plt.ylabel("Late Delivery Rate (%)")
plt.xlabel("Customer State")
plt.tight_layout()
plt.savefig(FIG_DIR / "top10_states_late_rate.png", dpi=150)
plt.close()

# Plot 3: Late Rate by Month
plt.figure(figsize=(8, 4))
sns.lineplot(data=df_month, x="purchase_month", y="late_rate_pct", marker="o", linewidth=2.5, color="#e63946")
plt.title("Seasonal Trend: Late Delivery Rate by Purchase Month")
plt.ylabel("Late Delivery Rate (%)")
plt.xlabel("Month (1 = Jan, 12 = Dec)")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.savefig(FIG_DIR / "late_rate_by_month.png", dpi=150)
plt.close()

conn.close()
print(f"Saved 3 EDA charts to {FIG_DIR}/")
