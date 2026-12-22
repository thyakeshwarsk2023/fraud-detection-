import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Set, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve
from src.graph_engine import UnionFind


def ring_grouped_chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dsu = UnionFind()
    senders = df["sender_id"].astype(str).tolist()
    receivers = df["receiver_id"].astype(str).tolist()
    ring_ids = df["ring_id"].tolist()
    timestamps = df["timestamp"].to_numpy()

    for s, r, ring_id in zip(senders, receivers, ring_ids):
        dsu.union(s, r)
        if pd.notna(ring_id) and str(ring_id).strip() != "":
            dsu.union(s, f"__RING__{ring_id}")

    comp_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, s in enumerate(senders):
        root = dsu.find(s)
        comp_indices[root].append(idx)

    t1 = float(np.quantile(timestamps, train_frac))
    t2 = float(np.quantile(timestamps, train_frac + val_frac))

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for comp in comp_indices.values():
        comp_ts = timestamps[comp]
        c_min = float(comp_ts.min())
        c_max = float(comp_ts.max())
        if c_max <= t1:
            train_idx.extend(comp)
        elif c_min > t1 and c_max <= t2:
            val_idx.extend(comp)
        elif c_min > t2:
            test_idx.extend(comp)

    train_arr = np.array(sorted(train_idx), dtype=np.int64)
    val_arr = np.array(sorted(val_idx), dtype=np.int64)
    test_arr = np.array(sorted(test_idx), dtype=np.int64)

    assert len(train_arr) > 0 and len(val_arr) > 0 and len(test_arr) > 0, "Empty split after chronological purge"
    assert float(timestamps[train_arr].max()) <= float(timestamps[val_arr].min()), "Train/Val timestamp overlap"
    assert float(timestamps[val_arr].max()) <= float(timestamps[test_arr].min()), "Val/Test timestamp overlap"

    def _accounts_and_rings(indices: np.ndarray) -> Tuple[Set[str], Set[str]]:
        sub = df.iloc[indices]
        accs = set(sub["sender_id"].astype(str)).union(set(sub["receiver_id"].astype(str)))
        rings = set(sub["ring_id"].dropna().astype(str))
        return accs, rings

    tr_acc, tr_ring = _accounts_and_rings(train_arr)
    va_acc, va_ring = _accounts_and_rings(val_arr)
    te_acc, te_ring = _accounts_and_rings(test_arr)

    assert tr_acc.isdisjoint(va_acc), "Account overlap between train and val"
    assert tr_acc.isdisjoint(te_acc), "Account overlap between train and test"
    assert va_acc.isdisjoint(te_acc), "Account overlap between val and test"
    assert tr_ring.isdisjoint(va_ring), "Ring overlap between train and val"
    assert tr_ring.isdisjoint(te_ring), "Ring overlap between train and test"
    assert va_ring.isdisjoint(te_ring), "Ring overlap between val and test"

    return train_arr, val_arr, test_arr


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_fpr: float = 0.01,
    min_precision: float = 0.85,
) -> float:
    prec, rec, pr_thr = precision_recall_curve(y_true, y_prob)
    if len(pr_thr) == 0:
        return 0.5
    p = prec[:-1]
    r = rec[:-1]
    f1 = (2.0 * p * r) / np.maximum(p + r, 1e-9)

    neg_total = max(1, int(np.sum(y_true == 0)))
    pos_total = max(1, int(np.sum(y_true == 1)))
    tp = r * pos_total
    fp = np.where(p > 0.0, tp * (1.0 - p) / np.maximum(p, 1e-9), neg_total)
    fpr = fp / float(neg_total)

    valid = np.where((p >= min_precision) & (fpr <= max_fpr))[0]
    if len(valid) > 0:
        best_i = valid[int(np.argmax(f1[valid]))]
        return float(pr_thr[best_i])

    valid_fpr = np.where(fpr <= max_fpr)[0]
    if len(valid_fpr) > 0:
        best_i = valid_fpr[int(np.argmax(f1[valid_fpr]))]
        return float(pr_thr[best_i])

    return float(pr_thr[int(np.argmax(f1))])


def evaluate_model(
    name: str,
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    X_test: pd.DataFrame,
    test_df: pd.DataFrame,
    threshold: float,
    feature_latency_ms: float = 0.0,
    shap_latency_ms: float = 0.0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    y_prob = predict_fn(X_test)
    inference_ms = (time.perf_counter() - t0) * 1000.0

    y_true = test_df["is_fraud"].to_numpy(dtype=np.int64)
    pr_auc = float(average_precision_score(y_true, y_prob))

    k = min(100, len(y_true))
    top_k_idx = np.argsort(y_prob)[::-1][:k]
    precision_at_100 = float(np.mean(y_true[top_k_idx]))

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid_fpr = np.where(fpr <= 0.01)[0]
    recall_at_1pct_fpr = float(np.max(tpr[valid_fpr])) if len(valid_fpr) > 0 else 0.0

    flagged = y_prob >= threshold
    test_rings = test_df["ring_id"].dropna().unique()
    if len(test_rings) > 0:
        flagged_rings = set(test_df.loc[flagged, "ring_id"].dropna().astype(str))
        ring_capture_rate = float(len(flagged_rings) / len(test_rings))
    else:
        ring_capture_rate = 0.0

    end_to_end_ms = feature_latency_ms + inference_ms + shap_latency_ms

    return {
        "model": name,
        "pr_auc": round(pr_auc, 4),
        "precision_at_100": round(precision_at_100, 4),
        "recall_at_1pct_fpr": round(recall_at_1pct_fpr, 4),
        "case_ring_capture_rate": round(ring_capture_rate, 4),
        "inference_latency_ms": round(inference_ms, 2),
        "feature_extraction_ms": round(feature_latency_ms, 2),
        "shap_latency_ms": round(shap_latency_ms, 2),
        "end_to_end_latency_ms": round(end_to_end_ms, 2),
        "threshold_used": round(float(threshold), 4),
    }
