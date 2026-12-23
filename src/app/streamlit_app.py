import sqlite3
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Olist E-Commerce SLA Intelligence",
    page_icon="📦",
    layout="wide",
)

DB_PATH = Path("data/warehouse.db")
MODEL_PATH = Path("models/delivery_delay_model.joblib")
FIG_DIR = Path("reports/figures")


def init_audit_table():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS gold_sla_predictions_log (
            prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_timestamp TEXT,
            customer_state TEXT,
            seller_state TEXT,
            primary_category TEXT,
            estimated_delivery_days INTEGER,
            total_weight_g REAL,
            total_price REAL,
            total_freight REAL,
            predicted_delay_prob REAL,
            alert_threshold REAL,
            predicted_is_late INTEGER,
            risk_tier TEXT
        )
        """
    )
    conn.commit()
    conn.close()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_test_probs():
    """Load the chronological 20% test set once to power the live ROI calculator."""
    if not DB_PATH.exists():
        return None, None
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM gold_orders_sla", conn)
    conn.close()
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
    df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)
    split_idx = int(len(df) * 0.8)
    X_test = df.drop(columns=["order_id", "order_purchase_timestamp", "is_late"]).iloc[split_idx:]
    y_test = df["is_late"].iloc[split_idx:].values
    probs = load_model().predict_proba(X_test)[:, 1]
    return y_test, probs


def log_prediction(row: dict):
    conn = sqlite3.connect(DB_PATH)
    cols = ", ".join(row.keys())
    placeholders = ", ".join(["?"] * len(row))
    conn.execute(
        f"INSERT INTO gold_sla_predictions_log ({cols}) VALUES ({placeholders})",
        list(row.values()),
    )
    conn.commit()
    conn.close()


def get_top_drivers(pipe, input_df: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """Compute per-order Logistic Regression contributions (coef * transformed value)."""
    pre = pipe.named_steps["preprocessor"]
    clf = pipe.named_steps["model"]
    if not hasattr(clf, "coef_"):
        return pd.DataFrame()
    feature_names = pre.get_feature_names_out()
    X_trans = pre.transform(input_df)[0]
    contribs = X_trans * clf.coef_[0]
    df_c = pd.DataFrame({"feature": feature_names, "contribution": contribs})
    df_c = df_c[df_c["contribution"].abs() > 1e-6].copy()
    df_c["abs_c"] = df_c["contribution"].abs()
    df_c = df_c.sort_values("abs_c", ascending=False).head(top_n).sort_values("contribution")
    # Clean readable names
    df_c["feature"] = (
        df_c["feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
        .str.replace("_", " ")
    )
    return df_c[["feature", "contribution"]]


# --- Presets in Session State ---
PRESETS = {
    "local": dict(
        customer_state="SP", seller_state="SP", primary_category="housewares",
        primary_payment_type="credit_card", estimated_delivery_days=10,
        purchase_month=5, purchase_dayofweek=3, purchase_hour=11,
        total_price=90.0, total_freight=12.0, total_weight_g=500.0, item_count=1,
    ),
    "peak": dict(
        customer_state="RJ", seller_state="SP", primary_category="health_beauty",
        primary_payment_type="credit_card", estimated_delivery_days=18,
        purchase_month=11, purchase_dayofweek=6, purchase_hour=19,
        total_price=180.0, total_freight=28.0, total_weight_g=2500.0, item_count=2,
    ),
    "high_risk": dict(
        customer_state="PA", seller_state="SP", primary_category="furniture_decor",
        primary_payment_type="boleto", estimated_delivery_days=25,
        purchase_month=12, purchase_dayofweek=1, purchase_hour=21,
        total_price=350.0, total_freight=95.0, total_weight_g=8000.0, item_count=1,
    ),
}

if "form_vals" not in st.session_state:
    st.session_state.form_vals = PRESETS["peak"].copy()

st.title("📦 E-Commerce Delivery Delay & SLA Intelligence Platform")
st.caption("Azure Blob Storage • PySpark ETL (Bronze/Silver/Gold) • SQLite Warehouse • Scikit-learn • Docker")

if not MODEL_PATH.exists():
    st.error(f"Model file not found at `{MODEL_PATH}`. Run `python src/training/train_models.py` first.")
    st.stop()

model = load_model()
if DB_PATH.exists():
    init_audit_table()

# --- Sidebar: Threshold + Operations ROI Calculator ---
st.sidebar.header("⚙️ SLA Decision Settings")
threshold = st.sidebar.slider(
    "Alert Threshold (Delay Risk %)",
    min_value=30,
    max_value=80,
    value=60,
    step=5,
    help="60% matches the best F1-score balance (0.1674) on the time-based test set.",
)

st.sidebar.markdown("---")
st.sidebar.header("💰 Operations ROI Calculator")
late_cost = st.sidebar.number_input("Avg. Cost of a Late Delivery (₹)", 50, 5000, 350, step=50)
action_cost = st.sidebar.number_input("Cost of Proactive Action / Upgrade (₹)", 10, 1000, 80, step=10)

y_test, test_probs = load_test_probs()
if y_test is not None:
    preds_t = (test_probs >= threshold / 100.0).astype(int)
    tp = int(((preds_t == 1) & (y_test == 1)).sum())
    fp = int(((preds_t == 1) & (y_test == 0)).sum())
    fn = int(((preds_t == 0) & (y_test == 1)).sum())
    tn = int(((preds_t == 0) & (y_test == 0)).sum())

    # Baseline: do nothing, pay late_cost on every actual late order
    baseline_cost = (tp + fn) * late_cost
    # With model: assume proactive action saves ~70% of late_cost on caught orders (TP)
    mitigated_cost = fn * late_cost + (tp + fp) * action_cost + tp * (late_cost * 0.30)
    savings = baseline_cost - mitigated_cost

    st.sidebar.metric("Estimated Net Impact (Test Set)", f"₹{savings:,.0f}",
                      delta="Profitable" if savings >= 0 else "Too many false alarms")
    st.sidebar.caption(f"At **{threshold}%** threshold → Caught: **{tp:,}** | Missed: **{fn:,}** | False Alarms: **{fp:,}**")

# --- Main Tabs ---
tab_pred, tab_insights, tab_log = st.tabs([
    "🔮 Predict & Explain",
    "📊 SLA Insights (EDA)",
    "🗄️ Audit Log (SQLite)",
])

with tab_pred:
    st.markdown("**Quick Demo Scenarios (One-Click):**")
    pcol1, pcol2, pcol3 = st.columns(3)
    if pcol1.button("🟢 Fast Local Order (SP → SP)", use_container_width=True):
        st.session_state.form_vals = PRESETS["local"].copy()
    if pcol2.button("🟡 Peak Season Standard (SP → RJ)", use_container_width=True):
        st.session_state.form_vals = PRESETS["peak"].copy()
    if pcol3.button("🔴 High-Risk Cross-Country (SP → PA)", use_container_width=True):
        st.session_state.form_vals = PRESETS["high_risk"].copy()

    fv = st.session_state.form_vals
    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    states_c = ["SP", "RJ", "MG", "RS", "PR", "BA", "SC", "GO", "PE", "CE", "PA", "MA", "AL"]
    states_s = ["SP", "MG", "PR", "RJ", "SC", "RS", "DF", "BA", "GO"]
    cats = ["bed_bath_table", "health_beauty", "sports_leisure", "computers_accessories",
            "furniture_decor", "housewares", "watches_gifts", "telephony", "auto"]
    pays = ["credit_card", "boleto", "voucher", "debit_card"]

    with col1:
        customer_state = st.selectbox("Customer State", states_c, index=states_c.index(fv["customer_state"]))
        seller_state = st.selectbox("Seller State", states_s, index=states_s.index(fv["seller_state"]))
        primary_category = st.selectbox("Product Category", cats, index=cats.index(fv["primary_category"]))
        primary_payment_type = st.selectbox("Payment Type", pays, index=pays.index(fv["primary_payment_type"]))

    with col2:
        estimated_delivery_days = st.slider("Estimated Delivery Window (days)", 3, 60, int(fv["estimated_delivery_days"]))
        purchase_month = st.slider("Purchase Month", 1, 12, int(fv["purchase_month"]))
        purchase_dayofweek = st.slider("Day of Week (1=Sun, 7=Sat)", 1, 7, int(fv["purchase_dayofweek"]))
        purchase_hour = st.slider("Purchase Hour (0-23)", 0, 23, int(fv["purchase_hour"]))

    with col3:
        total_price = st.number_input("Total Price (BRL)", 5.0, 5000.0, float(fv["total_price"]), step=10.0)
        total_freight = st.number_input("Total Freight Cost (BRL)", 0.0, 500.0, float(fv["total_freight"]), step=5.0)
        total_weight_g = st.number_input("Total Weight (grams)", 50.0, 30000.0, float(fv["total_weight_g"]), step=100.0)
        item_count = st.number_input("Number of Items", 1, 20, int(fv["item_count"]), step=1)

    same_state = 1 if customer_state == seller_state else 0
    is_weekend_order = 1 if purchase_dayofweek in (1, 7) else 0
    freight_to_price_ratio = round(total_freight / total_price, 4) if total_price > 0 else 0.0

    input_df = pd.DataFrame([{
        "estimated_delivery_days": estimated_delivery_days,
        "purchase_month": purchase_month,
        "purchase_dayofweek": purchase_dayofweek,
        "purchase_hour": purchase_hour,
        "is_weekend_order": is_weekend_order,
        "same_state": same_state,
        "customer_state": customer_state,
        "seller_state": seller_state,
        "primary_category": primary_category,
        "primary_payment_type": primary_payment_type,
        "item_count": item_count,
        "distinct_sellers": 1,
        "total_price": total_price,
        "total_freight": total_freight,
        "freight_to_price_ratio": freight_to_price_ratio,
        "total_weight_g": total_weight_g,
        "avg_length_cm": 30.0,
        "avg_height_cm": 15.0,
        "avg_width_cm": 20.0,
        "total_payment": total_price + total_freight,
        "max_installments": 3,
    }])

    if st.button("Predict SLA Delay Risk", type="primary"):
        prob = float(model.predict_proba(input_df)[0][1])
        prob_pct = prob * 100
        is_late = 1 if prob_pct >= threshold else 0
        risk_tier = "High" if is_late else ("Medium" if prob_pct >= threshold * 0.7 else "Low")

        rcol1, rcol2 = st.columns([1.2, 1])
        with rcol1:
            st.subheader(f"Predicted Delay Risk: **{prob_pct:.1f}%** ({risk_tier})")
            st.progress(min(max(prob, 0.0), 1.0))

            if is_late == 1:
                st.error(f"SLA BREACH ALERT — Above your {threshold}% alert threshold.")
                st.markdown("**Recommended Operations Actions:**")
                if same_state == 0:
                    st.write("- Cross-state shipment: prioritize a faster regional courier hub.")
                if total_weight_g >= 5000:
                    st.write("- Heavy parcel (≥5 kg): schedule pickup earlier to reduce hub dwell time.")
                st.write("- Send a proactive delivery-window update to reduce 1-star review risk.")
            else:
                st.success(f"ON-TIME EXPECTED — Below your {threshold}% alert threshold.")

        with rcol2:
            st.markdown("**Why This Score? (Top Model Drivers)**")
            drivers = get_top_drivers(model, input_df, top_n=8)
            if not drivers.empty:
                fig, ax = plt.subplots(figsize=(5, 3.2))
                colors = ["#e63946" if v > 0 else "#2a9d8f" for v in drivers["contribution"]]
                ax.barh(drivers["feature"], drivers["contribution"], color=colors)
                ax.axvline(0, color="#666", linewidth=0.8)
                ax.set_xlabel("Log-Odds Push (Red = Later, Green = On-Time)")
                ax.tick_params(axis="y", labelsize=8)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        if DB_PATH.exists():
            log_prediction({
                "prediction_timestamp": datetime.utcnow().isoformat(timespec="seconds"),
                "customer_state": customer_state,
                "seller_state": seller_state,
                "primary_category": primary_category,
                "estimated_delivery_days": estimated_delivery_days,
                "total_weight_g": total_weight_g,
                "total_price": total_price,
                "total_freight": total_freight,
                "predicted_delay_prob": round(prob, 4),
                "alert_threshold": threshold / 100.0,
                "predicted_is_late": is_late,
                "risk_tier": risk_tier,
            })
            st.caption("Saved this prediction to SQLite table `gold_sla_predictions_log`.")

with tab_insights:
    st.subheader("Key Delivery Performance KPIs (Gold Layer)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Delivered Orders", "96,470")
    k2.metric("Overall Late Rate", "8.11%")
    k3.metric("Winner ROC-AUC", "0.7171")
    k4.metric("Raw Tables in Azure", "9 CSVs")

    st.markdown("---")
    c1, c2 = st.columns(2)
    p1 = FIG_DIR / "late_rate_by_route.png"
    p2 = FIG_DIR / "top10_states_late_rate.png"
    p3 = FIG_DIR / "late_rate_by_month.png"

    if p1.exists():
        c1.image(str(p1), caption="Cross-state routes breach SLA far more often than same-state routes.", use_container_width=True)
    if p2.exists():
        c2.image(str(p2), caption="Top 10 customer states with highest SLA breach rate (n ≥ 500).", use_container_width=True)
    if p3.exists():
        st.image(str(p3), caption="Seasonal late-delivery spikes across purchase months.", use_container_width=True)

with tab_log:
    if DB_PATH.exists():
        conn = sqlite3.connect(DB_PATH)
        log_df = pd.read_sql_query(
            "SELECT * FROM gold_sla_predictions_log ORDER BY prediction_id DESC LIMIT 25",
            conn,
        )
        conn.close()
        if log_df.empty:
            st.info("No predictions logged yet. Run a prediction on the first tab!")
        else:
            st.subheader("📌 Current Prediction (Latest)")
            current_df = log_df.head(1)
            st.dataframe(current_df, use_container_width=True)
            st.download_button(
                label="⬇️ Download Current Prediction (CSV)",
                data=current_df.to_csv(index=False).encode("utf-8"),
                file_name=f"current_prediction_{current_df['prediction_id'].iloc[0]}.csv",
                mime="text/csv",
            )

            st.markdown("---")
            st.subheader("🗂️ Recent Predictions History (SQLite)")
            st.dataframe(log_df, use_container_width=True)
            st.download_button(
                label="⬇️ Download Full Recent History (CSV)",
                data=log_df.to_csv(index=False).encode("utf-8"),
                file_name="recent_predictions_history.csv",
                mime="text/csv",
            )
    else:
        st.warning("SQLite database `data/warehouse.db` not found.")
