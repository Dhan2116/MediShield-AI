"""
fairness/monitor.py
Tracks per-client accuracy across rounds and flags fairness violations.
"""
from __future__ import annotations
from typing import Dict, List
from fairness.qfedavg import compute_fairness_metrics


class FairnessMonitor:
    def __init__(self, warning_gap: float = 0.10):
        self.warning_gap = warning_gap
        self.history: List[Dict] = []   # one entry per round

    def record_round(self, round_num: int, per_client_accuracies: Dict[str, float]) -> Dict:
        metrics = compute_fairness_metrics(per_client_accuracies)
        metrics["round"] = round_num
        self.history.append(metrics)

        if metrics.get("fairness_gap", 0) > self.warning_gap:
            print(
                f"  [FairnessMonitor] WARNING round {round_num}: "
                f"fairness gap = {metrics['fairness_gap']:.4f} "
                f"(threshold {self.warning_gap}). Consider q-FedAvg."
            )
        return metrics

    def get_history(self) -> List[Dict]:
        return self.history

    def latest(self) -> Dict:
        return self.history[-1] if self.history else {}

    def summary(self) -> Dict:
        if not self.history:
            return {}
        gaps = [h["fairness_gap"] for h in self.history if "fairness_gap" in h]
        return {
            "total_rounds": len(self.history),
            "avg_fairness_gap": round(sum(gaps) / len(gaps), 4) if gaps else 0,
            "max_fairness_gap": round(max(gaps), 4) if gaps else 0,
            "rounds_with_violations": sum(1 for g in gaps if g > self.warning_gap),
        }