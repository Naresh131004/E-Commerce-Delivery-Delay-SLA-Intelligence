import sqlite3
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

DB_PATH = Path("data/warehouse.db")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR = Path("reports/evaluation")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load Gold table from SQLite and sort chronologically
conn = sqlite3.connect(DB_PATH)
df = pd.read_sql_query("SELECT * FROM gold_orders_sla", conn)
conn.close()

df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)

# 2. Separate leak-free features (X) and target (y)
drop_cols = ["order_id", "order_purchase_timestamp", "is_late"]
X = df.drop(columns=drop_cols)
y = df["is_late"]

# 3. Strict 80/20 TIME-BASED split (train on past, test on future)
split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"Total orders : {len(df):,}")
print(f"Train (older): {len(X_train):,} | late rate: {y_train.mean()*100:.2f}%")
print(f"Test  (newer): {len(X_test):,} | late rate: {y_test.mean()*100:.2f}%\n")

# 4. Identify numeric vs categorical columns
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()

# 5. Preprocessing pipeline (handles missing values safely without leakage)
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols),
    ]
)

# 6. Define 3 lightweight, CPU-friendly models
models = {
    "Logistic Regression (Baseline)": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=150, max_depth=10, class_weight="balanced", random_state=42, n_jobs=2
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_iter=200, max_depth=6, class_weight="balanced", random_state=42
    ),
}

# 7. Train, evaluate, and compare
results = []
best_name = None
best_auc = -1.0
best_pipe = None
best_cm = None

for name, model in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    start = time.time()
    pipe.fit(X_train, y_train)
    elapsed = time.time() - start

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)

    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "ROC_AUC": round(auc, 4),
        "Train_sec": round(elapsed, 2),
    })

    if auc > best_auc:
        best_auc = auc
        best_name = name
        best_pipe = pipe
        best_cm = confusion_matrix(y_test, y_pred)

results_df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False)
print("--- MODEL COMPARISON (Time-Based Test Set) ---")
print(results_df.to_string(index=False))

# Save comparison table & winning model
results_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
model_path = MODEL_DIR / "delivery_delay_model.joblib"
joblib.dump(best_pipe, model_path)

tn, fp, fn, tp = best_cm.ravel()
print(f"\nWinner: {best_name} (ROC-AUC = {best_auc:.4f})")
print(f"Confusion Matrix -> TN: {tn:,} | FP: {fp:,} | FN: {fn:,} | TP: {tp:,}")
print(f"Saved pipeline  -> {model_path}")
print(f"Saved metrics   -> {REPORT_DIR / 'model_comparison.csv'}")
