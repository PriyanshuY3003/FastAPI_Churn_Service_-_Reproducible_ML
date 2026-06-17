"""
train_model.py
--------------
Trains an XGBoost churn-prediction model on the RFM modeling snapshot
and saves the artefact as model.pkl.

Usage:
    python train_model.py --data path/to/rfm_modeling_snapshot.csv

The saved model expects exactly these 8 features (in this order):
    recency_days, frequency, monetary, avg_order_value,
    ticket_count, return_rate, recent_sessions, total_orders
"""

import argparse
import json
import joblib
import os
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score,
    recall_score, average_precision_score
)
from xgboost import XGBClassifier

# ─────────────────────────────────────────────────────────────────────────────
# Column mapping: raw snapshot → API feature names
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "recency_days",    # days since last pre-snapshot order
    "frequency",       # order count in last 180 days
    "monetary",        # total INR spend in last 180 days
    "avg_order_value", # monetary / frequency (safe)
    "ticket_count",    # support tickets in last 90 days
    "return_rate",     # proportion of orders returned
    "recent_sessions", # web/app sessions last 30 days
    "total_orders",    # same as frequency (180d) — stable proxy for lifetime orders
]

TARGET_COL = "churn_next_60d"


def load_and_engineer(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path)

    # --- rename snapshot columns to API feature names ---
    df["frequency"]       = df["frequency_180d"]
    df["monetary"]        = df["monetary_180d"]
    df["ticket_count"]    = df["ticket_count_90d"]
    df["return_rate"]     = df["return_rate_180d"]
    df["recent_sessions"] = df["sessions_30d"]
    df["total_orders"]    = df["frequency_180d"]

    # safe average order value (avoid div-by-zero for 0-order customers)
    df["avg_order_value"] = np.where(
        df["frequency"] > 0,
        df["monetary"] / df["frequency"],
        0.0,
    )

    # fill any remaining NaN in feature columns with 0
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(0)

    return df


def evaluate(model, X, y, split_name: str) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred  = (proba >= 0.45).astype(int)
    metrics = {
        "split":          split_name,
        "roc_auc":        round(roc_auc_score(y, proba), 4),
        "pr_auc":         round(average_precision_score(y, proba), 4),
        "f1":             round(f1_score(y, pred), 4),
        "precision":      round(precision_score(y, pred, zero_division=0), 4),
        "recall":         round(recall_score(y, pred, zero_division=0), 4),
        "threshold":      0.45,
        "n_samples":      int(len(y)),
        "churn_rate":     round(float(y.mean()), 4),
    }
    return metrics


def main(data_path: str, model_out: str = "model.pkl", metrics_out: str = "metrics.json"):
    print(f"[1/5] Loading data from: {data_path}")
    df = load_and_engineer(data_path)

    train = df[df["split"] == "train"]
    val   = df[df["split"] == "validation"]
    test  = df[df["split"] == "test"]

    X_train, y_train = train[FEATURE_COLS], train[TARGET_COL]
    X_val,   y_val   = val[FEATURE_COLS],   val[TARGET_COL]
    X_test,  y_test  = test[FEATURE_COLS],  test[TARGET_COL]

    print(f"    Train: {len(X_train):,}  |  Val: {len(X_val):,}  |  Test: {len(X_test):,}")
    print(f"    Overall churn rate: {y_train.mean():.1%}")

    # ── Model: XGBoost with scale_pos_weight to handle class imbalance ────────
    print("[2/5] Training XGBoost model …")
    scale_pw = float((y_train == 0).sum() / (y_train == 1).sum())

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(
            n_estimators      = 300,
            max_depth         = 5,
            learning_rate     = 0.05,
            subsample         = 0.8,
            colsample_bytree  = 0.8,
            scale_pos_weight  = scale_pw,
            eval_metric       = "logloss",
            random_state      = 42,
            n_jobs            = -1,
        )),
    ])
    model.fit(X_train, y_train)

    # ── Evaluate ───────────────────────────────────────────────────────────────
    print("[3/5] Evaluating …")
    all_metrics = {
        "train":      evaluate(model, X_train, y_train, "train"),
        "validation": evaluate(model, X_val,   y_val,   "validation"),
        "test":       evaluate(model, X_test,  y_test,  "test"),
        "feature_cols": FEATURE_COLS,
    }

    for split, m in all_metrics.items():
        if isinstance(m, dict) and "roc_auc" in m:
            print(f"    [{split}]  ROC-AUC={m['roc_auc']}  F1={m['f1']}  "
                  f"Precision={m['precision']}  Recall={m['recall']}")

    # ── Save artefacts ─────────────────────────────────────────────────────────
    print(f"[4/5] Saving model  → {model_out}")
    joblib.dump(model, model_out)

    print(f"[5/5] Saving metrics → {metrics_out}")
    with open(metrics_out, "w") as f:
        json.dump(all_metrics, f, indent=2)

    print("\n✅Done.  model.pkl and metrics.json are ready.")
    print(f"    Validation ROC-AUC : {all_metrics['validation']['roc_auc']}")
    print(f"    Validation F1      : {all_metrics['validation']['f1']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train churn model and save model.pkl")
    parser.add_argument(
        "--data",
        default="data/rfm_modeling_snapshot.csv",
        help="Path to rfm_modeling_snapshot.csv (default: data/rfm_modeling_snapshot.csv)",
    )
    parser.add_argument("--model_out",   default="model.pkl",    help="Output path for model")
    parser.add_argument("--metrics_out", default="metrics.json", help="Output path for metrics")
    args = parser.parse_args()
    main(args.data, args.model_out, args.metrics_out)
