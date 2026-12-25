import math
from typing import Dict, Iterable, Optional
import numpy as np

BENFORD_PROBS = np.array([math.log10(1.0 + 1.0 / d) for d in range(1, 10)], dtype=np.float64)


def extract_leading_digit(amount: float) -> Optional[int]:
    val = abs(float(amount))
    if val <= 0.0:
        return None
    while val < 1.0:
        val *= 10.0
    while val >= 10.0:
        val /= 10.0
    digit = int(val)
    if 1 <= digit <= 9:
        return digit
    return None


class BenfordTracker:
    def __init__(self, min_samples: int = 3):
        self.min_samples = min_samples
        self.counts: Dict[str, np.ndarray] = {}
        self.totals: Dict[str, int] = {}

    def _compute_metrics(self, obs_counts: np.ndarray, total: int, amount: float) -> Dict[str, float]:
        digit = extract_leading_digit(amount)
        if total < self.min_samples or digit is None:
            return {
                "benford_digit_dev": 0.0,
                "benford_mad": 0.0,
                "benford_chi2": 0.0,
            }
        obs_probs = obs_counts / float(total)
        digit_dev = float(abs(obs_probs[digit - 1] - BENFORD_PROBS[digit - 1]))
        mad = float(np.mean(np.abs(obs_probs - BENFORD_PROBS)))
        expected_counts = BENFORD_PROBS * float(total)
        chi2 = float(np.sum(((obs_counts - expected_counts) ** 2) / np.maximum(expected_counts, 1e-9)))
        return {
            "benford_digit_dev": digit_dev,
            "benford_mad": mad,
            "benford_chi2": chi2,
        }

    def score(self, account_id: str, amount: float) -> Dict[str, float]:
        total = self.totals.get(account_id, 0)
        obs_counts = self.counts.get(account_id)
        if obs_counts is None:
            return {
                "benford_digit_dev": 0.0,
                "benford_mad": 0.0,
                "benford_chi2": 0.0,
            }
        return self._compute_metrics(obs_counts, total, amount)

    def score_aggregate(self, account_ids: Iterable[str], amount: float) -> Dict[str, float]:
        total = 0
        agg_counts = np.zeros(9, dtype=np.float64)
        for acc in account_ids:
            acc_total = self.totals.get(acc, 0)
            if acc_total > 0:
                total += acc_total
                agg_counts += self.counts[acc]
        return self._compute_metrics(agg_counts, total, amount)

    def update(self, account_id: str, amount: float) -> None:
        digit = extract_leading_digit(amount)
        if digit is None:
            return
        if account_id not in self.counts:
            self.counts[account_id] = np.zeros(9, dtype=np.float64)
            self.totals[account_id] = 0
        self.counts[account_id][digit - 1] += 1.0
        self.totals[account_id] += 1
