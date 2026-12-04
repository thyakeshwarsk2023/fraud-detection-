from typing import Any, Dict, List
import numpy as np
import pandas as pd
import shap

FEATURE_LABELS: Dict[str, str] = {
    "amount": "Transaction amount (INR)",
    "log_amount": "Log transaction amount",
    "hour_sin": "Hour-of-day (sin)",
    "hour_cos": "Hour-of-day (cos)",
    "sender_account_age_days": "Sender account age (days)",
    "receiver_account_age_days": "Receiver account age (days)",
    "sender_out_count_10m": "Sender 10m out count",
    "sender_out_vol_10m": "Sender 10m out volume",
    "sender_in_count_10m": "Sender 10m in count",
    "sender_in_vol_10m": "Sender 10m in volume",
    "sender_out_count_1h": "Sender 1h out count",
    "sender_out_vol_1h": "Sender 1h out volume",
    "sender_in_count_1h": "Sender 1h in count",
    "sender_in_vol_1h": "Sender 1h in volume",
    "sender_out_count_24h": "Sender 24h out count",
    "sender_out_vol_24h": "Sender 24h out volume",
    "sender_in_count_24h": "Sender 24h in count",
    "sender_in_vol_24h": "Sender 24h in volume",
    "receiver_in_count_10m": "Receiver 10m in count",
    "receiver_in_vol_10m": "Receiver 10m in volume",
    "receiver_in_count_1h": "Receiver 1h in count",
    "receiver_in_vol_1h": "Receiver 1h in volume",
    "receiver_in_count_24h": "Receiver 24h in count",
    "receiver_in_vol_24h": "Receiver 24h in volume",
    "sender_pass_through_hold_s": "Pass-through hold time (s)",
    "sender_time_since_last_inflow_s": "Time since last inflow (s)",
    "sender_net_retention_1h": "1h net retention ratio",
    "benford_digit_dev": "Benford leading-digit deviation",
    "benford_mad": "Benford MAD",
    "benford_chi2": "Benford chi-squared",
    "sender_in_degree": "Sender in-degree",
    "sender_out_degree": "Sender out-degree",
    "receiver_in_degree": "Receiver in-degree",
    "receiver_out_degree": "Receiver out-degree",
    "sender_unique_counterparties": "Sender unique counterparties",
    "receiver_unique_counterparties": "Receiver unique counterparties",
    "sender_pagerank": "Sender PageRank",
    "receiver_pagerank": "Receiver PageRank",
    "sender_scc_size": "Sender SCC size",
    "receiver_scc_size": "Receiver SCC size",
    "prior_cycle_count_3_5": "Prior 3-5 hop cycles",
    "closes_cycle_3_5": "Closes 3-5 hop cycle",
    "sender_shared_device_accounts": "Sender shared-device accounts",
    "receiver_shared_device_accounts": "Receiver shared-device accounts",
}


def explain_transactions(
    raw_xgb: Any,
    X: pd.DataFrame,
    top_k: int = 3,
) -> List[List[str]]:
    if len(X) == 0:
        return []
    explainer = shap.TreeExplainer(raw_xgb)
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        sv = np.asarray(shap_values[-1])
    else:
        sv = np.asarray(shap_values)
        if sv.ndim == 3:
            sv = sv[:, :, -1]

    feature_names = list(X.columns)
    values_arr = X.to_numpy()
    reasons_per_row: List[List[str]] = []

    for i in range(len(X)):
        row_sv = sv[i]
        pos_indices = [j for j in range(len(feature_names)) if row_sv[j] > 0.0]
        pos_indices.sort(key=lambda j: row_sv[j], reverse=True)
        row_reasons: List[str] = []
        for j in pos_indices[:top_k]:
            fname = feature_names[j]
            label = FEATURE_LABELS.get(fname, fname)
            fval = float(values_arr[i, j])
            contrib = float(row_sv[j])
            row_reasons.append(f"{label} = {fval:.2f} (+{contrib:.2f} log-odds)")
        reasons_per_row.append(row_reasons)

    return reasons_per_row
