from __future__ import annotations

import sys
import types

import numpy as np
import pytest
import torch

from models.explainer import PredictionExplainer


class DummyTorchModel:
    def eval(self) -> None:
        return None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        return torch.full((batch_size, 1), 0.8, dtype=torch.float32)


class DummyXGBoostWrapper:
    def __init__(self) -> None:
        self.model = object()


class DummyTreeExplainer:
    def __init__(self, model: object) -> None:
        self.expected_value = [0.2, 0.8]

    def shap_values(self, X: np.ndarray) -> list[np.ndarray]:
        return [
            np.array([[0.1, -0.2, 0.3]], dtype=float),
            np.array([[0.05, -0.1, 0.15]], dtype=float),
        ]


class DummyKernelExplainer:
    def __init__(self, predict_fn, background: np.ndarray) -> None:
        self.expected_value = np.array([0.2, 0.8], dtype=float)

    def shap_values(self, X: np.ndarray, nsamples: int = 100) -> list[np.ndarray]:
        return [
            np.array([[0.1, -0.2, 0.3]], dtype=float),
            np.array([[0.05, -0.1, 0.15]], dtype=float),
        ]


class CapturingKernelExplainer:
    captured_background: np.ndarray | None = None

    def __init__(self, predict_fn, background: np.ndarray) -> None:
        self.expected_value = 0.5
        CapturingKernelExplainer.captured_background = np.asarray(background)

    def shap_values(self, X: np.ndarray, nsamples: int = 100) -> np.ndarray:
        return np.array([[0.2, -0.1, 0.05]], dtype=float)


@pytest.mark.parametrize(
    "model_type, model, _explainer_factory",
    [
        ("pytorch", DummyTorchModel(), DummyKernelExplainer),
        ("xgboost", DummyXGBoostWrapper(), DummyTreeExplainer),
    ],
)
def test_explain_shap_handles_list_outputs(monkeypatch, model_type, model, _explainer_factory):
    fake_shap = types.SimpleNamespace(TreeExplainer=DummyTreeExplainer, KernelExplainer=DummyKernelExplainer)
    monkeypatch.setitem(sys.modules, "shap", fake_shap)

    explainer = PredictionExplainer(model=model, feature_names=["f1", "f2", "f3"], model_type=model_type)
    result = explainer.explain_shap(np.array([[1.0, 2.0, 3.0]], dtype=float))

    assert result["base_value"] == pytest.approx(0.8)
    assert result["prediction"] == pytest.approx(0.9)
    assert list(result["feature_importances"].keys()) == ["f1", "f2", "f3"]
    assert result["risk_level"] == "high"
    assert len(result["top_3_features"]) == 3


def test_explain_shap_single_row_builds_non_degenerate_background(monkeypatch):
    fake_shap = types.SimpleNamespace(TreeExplainer=DummyTreeExplainer, KernelExplainer=CapturingKernelExplainer)
    monkeypatch.setitem(sys.modules, "shap", fake_shap)

    explainer = PredictionExplainer(model=DummyTorchModel(), feature_names=["f1", "f2", "f3"], model_type="pytorch")
    result = explainer.explain_shap(np.array([[1.0, 2.0, 3.0]], dtype=float))

    background = CapturingKernelExplainer.captured_background
    assert background is not None
    assert background.ndim == 2
    assert background.shape[0] > 1
    assert result["feature_importances"]
