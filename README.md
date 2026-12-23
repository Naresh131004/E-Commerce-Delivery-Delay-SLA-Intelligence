# Olist E-Commerce SLA Breach Prediction & Explainable Analytics

An end-to-end hybrid **Cloud Data Engineering, Machine Learning, and Explainable Analytics** platform that predicts whether an online order will breach its promised delivery date (SLA) **before shipment**, explains the exact risk drivers behind every prediction, and calculates the financial trade-off of proactive operations actions.

Built on the multi-table **Olist Brazilian E-Commerce** dataset and engineered to run efficiently on a CPU-only **8 GB RAM Ubuntu laptop**.

---

## 1. Problem Statement & Why This Project Matters

E-commerce marketplaces lose customer trust, repeat orders, and money whenever a package arrives after its promised delivery date (**Service Level Agreement / SLA breach**).

- **Why traditional SQL / BI alone is not enough:** SQL can report *"Which states or sellers had late deliveries last month?"* (looking **backward**). Machine Learning learns pre-shipment patterns across route, product weight, category, freight cost, and timing to flag **high-risk orders before they ship** (looking **forward**).
- **Business Value:** Operations teams can tune an **Alert Threshold** based on real refund vs. mitigation costs, send proactive customer updates for medium-risk orders, and reserve express courier upgrades for critical-risk shipments.

---

## 2. Architecture Overview (Medallion Pipeline)

1. **Cloud Data Lake — Bronze Layer (Microsoft Azure Blob Storage):**
   All **9 raw Olist CSV tables (~120 MB)** are ingested and preserved untouched in **Azure Blob Storage** (`olist-bronze/raw/`) using `azure-storage-blob` and `.env` credential management.
2. **PySpark ETL — Silver Layer (`local[2]`, 1 GB RAM cap):**
   Reads raw CSVs, handles multi-line text, trims strings, casts timestamps and numeric types explicitly, deduplicates on primary keys, and saves compressed **Parquet** tables into `data/silver/`.
3. **PySpark Feature Pipeline — Gold Layer (`data/gold/orders_sla_gold`):**
   Aggregates multi-item and multi-payment tables to `1 row = 1 order_id`, joins 7 relational tables cleanly, derives the leak-free target `is_late`, and writes the final **Parquet** feature table.
4. **Analytical Warehouse (SQLite — `data/warehouse.db`):**
   Stores `96,470` delivered orders (`gold_orders_sla`) with SQL indexes and records live app predictions inside `gold_sla_predictions_log`.
5. **Machine Learning & Evaluation:**
   Strict chronological **80/20 time-based split** comparing 3 CPU-friendly models inside a leak-free Scikit-learn `Pipeline`.
6. **Interactive POC & Containerization:**
   **Streamlit** dashboard packaged inside a slim **Docker** container (`python:3.12-slim`) with one-click demo scenarios, per-order driver charts, an Operations ROI Calculator, EDA insights, and downloadable SQLite audit logs.

---

## 3. Data Challenges Faced & How We Solved Them

| Challenge | What Went Wrong / Risk | How We Solved It |
| :--- | :--- | :--- |
| **Azure Upload Timeout** | Uploading the largest file (`olist_geolocation_dataset.csv`, `58.44 MB`) hit `TimeoutError: The write operation timed out`. | Increased `connection_timeout=60` / `read_timeout=300`, set `max_concurrency=2`, and added skip-if-already-uploaded size verification in `src/ingestion/upload_to_azure.py`. |
| **PySpark Malformed CSV Parsing** | `olist_order_reviews_dataset.csv` failed with `CAST_INVALID_INPUT` because line breaks/quotes inside customer comments shifted a timestamp into the `review_score` (`INT`) column. | Added `.option("multiLine", "true").option("escape", '"')` in `src/etl/bronze_to_silver.py`, cleanly parsing all `99,224` review rows. |
| **Join Explosion (`1-to-N` Tables)** | Joining `orders` directly with `order_items` or `payments` duplicates orders that have multiple items/payments, distorting SLA metrics. | Aggregated `order_items` (`item_count`, `total_price`, `total_freight`, `total_weight_g`, etc.) and `payments` to `1 row per order_id` **before** joining. |
| **Data Leakage Prevention** | Columns recorded *after* purchase (`order_delivered_carrier_date`, `order_delivered_customer_date`) would give artificially high accuracy if fed as inputs. | Used post-purchase timestamps **strictly to build the target label (`is_late`)** and excluded them from ML input features. |
| **Severe Class Imbalance** | Only **8.11%** of delivered orders are late (`91.89%` on-time), so accuracy alone rewards predicting "on-time" for everything. | Used `class_weight="balanced"`, evaluated with **ROC-AUC, Precision, Recall, and F1**, and added a tunable **Alert Threshold** slider (`0.30`–`0.80`). |
| **8 GB RAM Hardware Constraint** | Running Spark, Docker, and browser together risks freezing or swap thrashing. | Configured PySpark in `local[2]` mode (`1g` driver RAM cap, UI disabled), stopped Spark before ML/Docker runs, and used `python:3.12-slim` for Docker. |

---

## 4. Key Formulas & Feature Engineering

- **Target Variable (`is_late`):**
  $$\text{is\_late} = \begin{cases} 1 & \text{if } \text{order\_delivered\_customer\_date} > \text{order\_estimated\_delivery\_date} \\ 0 & \text{otherwise} \end{cases}$$

- **Estimated Delivery Window (days):**
  $$\text{estimated\_delivery\_days} = \text{datediff}(\text{order\_estimated\_delivery\_date}, \text{order\_purchase\_timestamp})$$

- **Freight-to-Price Ratio:**
  $$\text{freight\_to\_price\_ratio} = \frac{\text{total\_freight}}{\text{total\_price}} \quad (\text{0.0 if } \text{total\_price} \le 0)$$

- **Weekend Order Flag (`is_weekend_order`):** `1` if `purchase_dayofweek` is Sunday (`1`) or Saturday (`7`), else `0`.
- **Same-State Flag (`same_state`):** `1` if `customer_state == seller_state`, else `0`.

- **Operations ROI Net Impact (Test Set Simulation):**
  $$\text{Baseline Cost} = (TP + FN) \times C_{\text{late}}$$
  $$\text{Mitigated Cost} = FN \times C_{\text{late}} + (TP + FP) \times C_{\text{action}} + TP \times (0.30 \times C_{\text{late}})$$
  $$\text{Estimated Net Savings} = \text{Baseline Cost} - \text{Mitigated Cost}$$
  *(Assumes proactive intervention reduces late-order penalty cost by ~70% on caught late orders `TP`, while incurring `C_action` on every alert `TP + FP`.)*

- **Per-Order Explainability (Logistic Regression Log-Odds Contribution):**
  $$\text{contribution}_j = x_{\text{transformed}, j} \times w_j$$
  Red bars (`> 0`) push delay risk **up**; green bars (`< 0`) pull delay risk **down**.

---

## 5. Dataset & Gold Layer Summary

- **Total raw tables uploaded to Azure Blob:** `9` CSV files (~120 MB total)
- **Total delivered orders (`gold_orders_sla`):** `96,470`
- **Late orders (`is_late = 1`):** `7,826` (**8.11%**)
- **On-time orders (`is_late = 0`):** `88,644` (**91.89%**)

---

## 6. Model Selection & Evaluation (Strict 80/20 Time-Based Split)

To mirror real-world forecasting (training on past orders to predict future orders), all `96,470` orders were sorted chronologically:
- **Train (older 80%):** `77,176` orders (`8.82%` late)
- **Test (newer 20%):** `19,294` orders (`5.29%` late)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Selected)** | **0.5679** | **0.0928** | **0.8159** | **0.1666** | **0.7171** | **5.83s** |
| HistGradientBoosting | 0.8649 | 0.1090 | 0.2165 | 0.1450 | 0.6815 | 2.32s |
| Random Forest | 0.7602 | 0.0535 | 0.2116 | 0.0854 | 0.5021 | 7.26s |

**Why Logistic Regression was selected:**
1. Achieved the highest **ROC-AUC (`0.7171`)**, **Recall (`81.59%` @ `0.50`)**, and **F1-Score (`0.1666`)** on unseen future orders.
2. Generalizes better than Random Forest (`0.5021` AUC) on sparse one-hot encoded states and categories across time.
3. Directly exposes feature coefficients (`coef_`) for lightweight, instant **per-order explainability** in Streamlit.

### Alert Threshold Trade-Off (Logistic Regression)

| Threshold | Accuracy | Precision | Recall | F1-Score |
| :---: | :---: | :---: | :---: | :---: |
| 0.30 | 0.2552 | 0.0652 | 0.9794 | 0.1222 |
| 0.40 | 0.3964 | 0.0748 | 0.9158 | 0.1384 |
| 0.50 | 0.5679 | 0.0928 | 0.8159 | 0.1666 |
| **0.60 (Default UI)** | **0.7272** | **0.0998** | **0.5181** | **0.1674** |
| 0.70 | 0.8408 | 0.1030 | 0.2605 | 0.1476 |
| 0.80 | 0.9124 | 0.1382 | 0.1254 | 0.1315 |

*(At default `0.50` with `class_weight="balanced"`, Confusion Matrix: `TN = 10,125 | FP = 8,148 | FN = 188 | TP = 833`.)*

---

## 7. Exploratory Data Analysis Charts

### Late Delivery Rate: Same-State vs Cross-State
![Late Rate by Route](reports/figures/late_rate_by_route.png)

### Top 10 Customer States by SLA Breach Rate (`n ≥ 500`)
![Top 10 States Late Rate](reports/figures/top10_states_late_rate.png)

### Seasonal Trend: Late Delivery Rate by Purchase Month
![Late Rate by Month](reports/figures/late_rate_by_month.png)

---

## 8. Interactive Streamlit POC Screenshots

### 1. Predict & Explain (Per-Order Risk Score + Top Model Drivers)
![Predict and Explain Dashboard](reports/figures/predict_and_explain.png)

### 2. SLA Insights (Gold Layer KPIs & EDA Charts)
![SLA Insights Dashboard](reports/figures/sla_insights.png)

### 3. Prediction Audit Log (SQLite Storage & CSV Download)
![SQLite Audit Log Dashboard](reports/figures/audit_log.png)

---

## 9. How to Run Locally & With Docker

### Local Setup

```bash
git clone <your-repo-url>
cd olist-sla-intelligence
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

streamlit run src/app/streamlit_app.py
```

### Run with Docker

```bash
docker build -t olist-sla-app .
docker run -p 8501:8501 olist-sla-app
```

---

## 10. Tech Stack

- **Cloud:** Microsoft Azure Blob Storage (`azure-storage-blob`, `python-dotenv`)
- **Data Engineering:** Apache Spark / PySpark (`local[2]`), OpenJDK 17, PyArrow, Parquet, SQLite (`sqlite3`), SQL
- **Data Science & ML:** Python, Pandas, NumPy, SciPy, Scikit-learn, Joblib, Matplotlib, Seaborn
- **App & Deployment:** Streamlit, Docker (`python:3.12-slim`), Git, GitHub

---

## 11. Future Improvements

- Engineer Haversine distance (km) between seller and customer zip codes using `olist_geolocation_dataset.csv`.
- Add historical seller late rate computed strictly on past orders before each split.
- Automate a feedback loop joining `gold_sla_predictions_log` with actual delivery outcomes to measure real-world false-alarm rates and trigger model retraining.

**Live Demo:** https://e-commerce-delivery-delay-sla-intelligence.streamlit.app/
