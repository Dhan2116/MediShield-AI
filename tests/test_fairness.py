"""
tests/test_fairness.py
"""
import numpy as np
import pytest
from fairness.qfedavg import qfedavg_aggregate, compute_fairness_metrics
from fairness.monitor import FairnessMonitor

SHAPE = (10, 5)


def rand_w():
    return [np.random.randn(*SHAPE).astype(np.float32)]


def test_qfedavg_shape_preserved():
    result = qfedavg_aggregate([rand_w(), rand_w(), rand_w()], [1.0, 0.5, 0.2])
    assert result[0].shape == SHAPE


def test_compute_fairness_perfect():
    m = compute_fairness_metrics({"h1": 0.85, "h2": 0.85, "h3": 0.85})
    assert m["variance"] == pytest.approx(0.0)
    assert m["is_fair"] is True


def test_compute_fairness_unfair():
    m = compute_fairness_metrics({"h1": 0.90, "h2": 0.50})
    assert m["fairness_gap"] == pytest.approx(0.40)
    assert m["is_fair"] is False


def test_monitor_records_history():
    mon = FairnessMonitor(warning_gap=0.10)
    mon.record_round(1, {"h1": 0.80, "h2": 0.82})
    mon.record_round(2, {"h1": 0.83, "h2": 0.84})
    assert len(mon.get_history()) == 2
    summary = mon.summary()
    assert summary["total_rounds"] == 2