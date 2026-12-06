import json
from pathlib import Path
import time
from typing import Any, Dict
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from ml.evaluate import evaluate_model, find_optimal_threshold, ring_grouped_chronological_split
from ml.explain import explain_transactions
from ml.features import ALL_FEATURES, TX_FEATURES, VELOCITY_FEATURES, build_point_in_time_features
from src.synthetic_data import generate_fraudgraph_dataset


def _make_xgb(scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=4,
    )


def run_training_pipeline(
    artifacts_dir: str = "artifacts",
    data_dir: str = "data",
    random_seed: int = 42,
) -> Dict[str, Any]:
    tx_df, acc_df = generate_fraudgraph_dataset(random_seed=random_seed)
    t_feat_start = time.perf_counter()
    X_all = build_point_in_time_features(tx_df, acc_df)
    total_feat_ms = (time.perf_counter() - t_feat_start) * 1000.0
    y_all = tx_df["is_fraud"].to_numpy(dtype=np.int64)

    train_idx, val_idx, test_idx = ring_grouped_chronological_split(tx_df)
    test_feat_ms = total_feat_ms * (len(test_idx) / max(1, len(tx_df)))

    y_train = y_all[train_idx]
    y_val = y_all[val_idx]
    test_df = tx_df.iloc[test_idx].reset_index(drop=True)

    pos_count = max(1, int(np.sum(y_train == 1)))
    neg_count = max(1, int(np.sum(y_train == 0)))
    spw = float(neg_count / pos_count)

    e1_cols = TX_FEATURES
    e1_model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    e1_model.fit(X_all.iloc[train_idx][e1_cols], y_train)
    e1_thr = find_optimal_threshold(y_val, e1_model.predict_proba(X_all.iloc[val_idx][e1_cols])[:, 1])
    e1_metrics = evaluate_model(
        "E1: Baseline (LogReg + Tabular)",
        lambda x: e1_model.predict_proba(x)[:, 1],
        X_all.iloc[test_idx][e1_cols],
        test_df,
        e1_thr,
        feature_latency_ms=test_feat_ms,
    )

    e2_cols = TX_FEATURES
    e2_model = _make_xgb(spw)
    e2_model.fit(X_all.iloc[train_idx][e2_cols], y_train)
    e2_thr = find_optimal_threshold(y_val, e2_model.predict_proba(X_all.iloc[val_idx][e2_cols])[:, 1])
    e2_metrics = evaluate_model(
        "E2: XGBoost (Tabular)",
        lambda x: e2_model.predict_proba(x)[:, 1],
        X_all.iloc[test_idx][e2_cols],
        test_df,
        e2_thr,
        feature_latency_ms=test_feat_ms,
    )

    e3_cols = TX_FEATURES + VELOCITY_FEATURES
    e3_model = _make_xgb(spw)
    e3_model.fit(X_all.iloc[train_idx][e3_cols], y_train)
    e3_thr = find_optimal_threshold(y_val, e3_model.predict_proba(X_all.iloc[val_idx][e3_cols])[:, 1])
    e3_metrics = evaluate_model(
        "E3: XGBoost (+ Velocity)",
        lambda x: e3_model.predict_proba(x)[:, 1],
        X_all.iloc[test_idx][e3_cols],
        test_df,
        e3_thr,
        feature_latency_ms=test_feat_ms,
    )

    e4_cols = ALL_FEATURES
    raw_xgb = _make_xgb(spw)
    raw_xgb.fit(X_all.iloc[train_idx][e4_cols], y_train)
    calibrated_e4 = CalibratedClassifierCV(FrozenEstimator(raw_xgb), method="sigmoid")
    calibrated_e4.fit(X_all.iloc[val_idx][e4_cols], y_val)

    e4_val_probs = calibrated_e4.predict_proba(X_all.iloc[val_idx][e4_cols])[:, 1]
    e4_thr = find_optimal_threshold(y_val, e4_val_probs)

    e4_test_probs = calibrated_e4.predict_proba(X_all.iloc[test_idx][e4_cols])[:, 1]
    top_alert_positions = np.argsort(e4_test_probs)[::-1][:5]
    top_alert_X = X_all.iloc[test_idx].iloc[top_alert_positions][e4_cols]
    t_shap_start = time.perf_counter()
    sample_reasons = explain_transactions(raw_xgb, top_alert_X, top_k=3)
    shap_ms = (time.perf_counter() - t_shap_start) * 1000.0

    e4_metrics = evaluate_model(
        "E4: Full FraudGraph (Calibrated XGB + Benford + Graph)",
        lambda x: calibrated_e4.predict_proba(x)[:, 1],
        X_all.iloc[test_idx][e4_cols],
        test_df,
        e4_thr,
        feature_latency_ms=test_feat_ms,
        shap_latency_ms=shap_ms,
    )

    sample_alerts = []
    for pos, reasons in zip(top_alert_positions, sample_reasons):
        row = test_df.iloc[int(pos)]
        sample_alerts.append({
            "tx_id": str(row["tx_id"]),
            "sender_id": str(row["sender_id"]),
            "receiver_id": str(row["receiver_id"]),
            "amount": float(row["amount"]),
            "score": round(float(e4_test_probs[int(pos)]), 4),
            "is_fraud": int(row["is_fraud"]),
            "pattern_type": str(row["pattern_type"]),
            "reasons": reasons,
        })

    fraud_amts = tx_df.loc[tx_df["is_fraud"] == 1, "amount"]
    legit_amts = tx_df.loc[tx_df["is_fraud"] == 0, "amount"]
    dataset_summary = {
        "total_rows": int(len(tx_df)),
        "fraud_rows": int((tx_df["is_fraud"] == 1).sum()),
        "fraud_rate": round(float((tx_df["is_fraud"] == 1).mean()), 4),
        "distinct_rings": int(tx_df["ring_id"].dropna().nunique()),
        "splits": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "amount_overlap": {
            "legit_min": round(float(legit_amts.min()), 2),
            "legit_median": round(float(legit_amts.median()), 2),
            "legit_max": round(float(legit_amts.max()), 2),
            "fraud_min": round(float(fraud_amts.min()), 2),
            "fraud_median": round(float(fraud_amts.median()), 2),
            "fraud_max": round(float(fraud_amts.max()), 2),
        },
    }

    report = {
        "dataset": dataset_summary,
        "ablation": [e1_metrics, e2_metrics, e3_metrics, e4_metrics],
        "sample_alerts": sample_alerts,
    }

    Path(artifacts_dir).mkdir(parents=True, exist_ok=True)
    Path(data_dir).mkdir(parents=True, exist_ok=True)

    with open(Path(artifacts_dir) / "ablation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    joblib.dump(
        {
            "calibrated_model": calibrated_e4,
            "raw_xgb": raw_xgb,
            "feature_names": e4_cols,
            "threshold": e4_thr,
        },
        Path(artifacts_dir) / "fraudgraph_e4.joblib",
    )

    tx_df.to_csv(Path(data_dir) / "transactions.csv", index=False)
    acc_df.to_csv(Path(data_dir) / "accounts.csv", index=False)

    return report


if __name__ == "__main__":
    result = run_training_pipeline()
    print(json.dumps(result, indent=2))
