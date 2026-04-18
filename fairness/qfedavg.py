"""
fairness/qfedavg.py
q-FedAvg implementation (Li et al., 2020).
Hospitals with higher loss receive larger update weights —
this lifts under-resourced hospitals and prevents large urban
hospitals from dominating the global model.
"""
from __future__ import annotations
from typing import List, Dict, Tuple
import numpy as np


def qfedavg_aggregate(
    weights_list: List[List[np.ndarray]],
    losses_list: List[float],
    learning_rate: float = 0.1,
    q: float = 0.2,
) -> List[np.ndarray]:
    """
    q-FedAvg aggregation.

    Args:
        weights_list:  model weights from each client
        losses_list:   local loss from each client
        learning_rate: server lr (controls update magnitude)
        q:             fairness param — higher = more equity focus
                       q=0 → standard FedAvg; q=1 → strong fairness

    Returns:
        Aggregated global weights
    """
    deltas = [loss ** q / learning_rate for loss in losses_list]
    total_delta = sum(deltas)

    if total_delta < 1e-10:
        # All losses zero — fall back to simple average
        n = len(weights_list)
        aggregated = [np.zeros_like(w) for w in weights_list[0]]
        for weights in weights_list:
            for i, layer in enumerate(weights):
                aggregated[i] += layer / n
        return aggregated

    aggregated = [np.zeros_like(w) for w in weights_list[0]]
    for weights, delta in zip(weights_list, deltas):
        proportion = delta / total_delta
        for i, layer in enumerate(weights):
            aggregated[i] += proportion * layer

    return aggregated


def compute_fairness_metrics(
    per_client_accuracies: Dict[str, float],
) -> Dict[str, float]:
    """
    Compute fairness statistics across hospital clients.

    Returns:
        variance, min/max accuracy, fairness_gap, is_fair flag
    """
    if not per_client_accuracies:
        return {}

    values = list(per_client_accuracies.values())
    variance = float(np.var(values))
    min_acc = float(np.min(values))
    max_acc = float(np.max(values))
    gap = max_acc - min_acc

    return {
        "variance": round(variance, 6),
        "min_accuracy": round(min_acc, 4),
        "max_accuracy": round(max_acc, 4),
        "mean_accuracy": round(float(np.mean(values)), 4),
        "fairness_gap": round(gap, 4),
        "is_fair": bool(variance < 0.05),
        "num_clients": len(values),
    }