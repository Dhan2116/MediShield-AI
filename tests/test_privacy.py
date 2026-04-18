"""
tests/test_privacy.py
"""
import warnings
import pytest
from server.privacy_accountant import PrivacyAccountant


def test_register_and_record():
    acc = PrivacyAccountant(epsilon_budget=8.0, delta=1e-5)
    acc.register_client("h1")
    acc.record_round("h1", 1, 0.5, 1e-6)
    budget = acc.get_remaining_budget("h1")
    assert budget["epsilon_used"] == pytest.approx(0.5)
    assert budget["epsilon_remaining"] == pytest.approx(7.5)


def test_budget_exhaustion():
    acc = PrivacyAccountant(epsilon_budget=1.0)
    acc.register_client("h2")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        acc.record_round("h2", 1, 1.5, 1e-6)
    assert acc.is_budget_exhausted("h2")


def test_active_clients():
    acc = PrivacyAccountant(epsilon_budget=8.0)
    acc.register_client("h1")
    acc.register_client("h2")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        acc.record_round("h2", 1, 9.0, 1e-6)   # exhaust h2
    active = acc.get_active_clients()
    assert "h1" in active
    assert "h2" not in active


def test_audit_report_structure():
    acc = PrivacyAccountant(epsilon_budget=8.0)
    acc.register_client("h1")
    acc.record_round("h1", 1, 0.3, 1e-6)
    report = acc.export_audit_report()
    assert "clients" in report
    assert "h1" in report["clients"]
    assert len(report["clients"]["h1"]["history"]) == 1