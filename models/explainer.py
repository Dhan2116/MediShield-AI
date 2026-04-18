"""
models/explainer.py
SHAP + LIME wrappers. Returns human-readable feature explanations
alongside every prediction so clinicians understand WHY a patient is high-risk.
"""
from __future__ import annotations
from typing import List, Dict, Any, Optional
import numpy as np
import torch
import torch.nn as nn


class PredictionExplainer:
    def __init__(self, model: Any, feature_names: List[str], model_type: str = "pytorch"):
        self.model = model
        self.feature_names = feature_names
        self.model_type = model_type

    # ── SHAP ─────────────────────────────────────────────────────────────────
    def explain_shap(self, X: np.ndarray, background: Optional[np.ndarray] = None) -> Dict[str, Any]:
        import shap

        if self.model_type == "xgboost":
            explainer = shap.TreeExplainer(self.model.model)
            shap_values = explainer.shap_values(X)
            base_value = self._scalar_value(explainer.expected_value)
        else:
            # PyTorch — wrap as callable
            def predict_fn(x):
                self.model.eval()
                with torch.no_grad():
                    t = torch.from_numpy(np.asarray(x, dtype=np.float32))
                    return self.model(t).detach().cpu().numpy().reshape(-1)

            bg = self._resolve_background(X, background)
            explainer = shap.KernelExplainer(predict_fn, bg)
            shap_values = explainer.shap_values(X, nsamples=100)
            base_value = self._scalar_value(explainer.expected_value)

        shap_values = self._normalize_shap_values(shap_values, X.shape[-1])
        if shap_values.ndim == 1:
            shap_values = shap_values.reshape(1, -1)

        importance = {
            name: self._finite_float(value)
            for name, value in zip(self.feature_names, shap_values[0].tolist())
        }
        sorted_imp = sorted(importance.items(), key=lambda x: abs(x[1]), reverse=True)

        prediction = base_value + float(shap_values[0].sum())
        prediction = float(np.clip(prediction, 0, 1))

        return {
            "feature_importances": importance,
            "base_value": base_value,
            "prediction": prediction,
            "top_3_features": sorted_imp[:3],
            "risk_level": self._risk_level(prediction),
            "human_readable": self._human_readable(sorted_imp[:3], prediction),
        }

    # ── LIME ─────────────────────────────────────────────────────────────────
    def explain_lime(self, X_instance: np.ndarray, X_train: np.ndarray) -> Dict:
        from lime import lime_tabular

        def predict_fn(x):
            if self.model_type == "xgboost":
                return np.column_stack([
                    1 - self.model.predict_proba(x),
                    self.model.predict_proba(x),
                ])
            self.model.eval()
            with torch.no_grad():
                t = torch.from_numpy(x.astype(np.float32))
                probs = self.model(t).squeeze().numpy()
            return np.column_stack([1 - probs, probs])

        explainer = lime_tabular.LimeTabularExplainer(
            training_data=X_train,
            feature_names=self.feature_names,
            class_names=["no disease", "disease"],
            mode="classification",
        )
        exp = explainer.explain_instance(X_instance.flatten(), predict_fn, num_features=len(self.feature_names))
        importance = dict(exp.as_list())
        sorted_imp = sorted(importance.items(), key=lambda x: abs(x[1]), reverse=True)
        prediction = float(predict_fn(X_instance.reshape(1, -1))[0][1])

        return {
            "feature_importances": importance,
            "base_value": 0.5,
            "prediction": prediction,
            "top_3_features": sorted_imp[:3],
            "risk_level": self._risk_level(prediction),
            "human_readable": self._human_readable(sorted_imp[:3], prediction),
        }

    def explain_prediction(
        self,
        X_instance: np.ndarray,
        method: str = "shap",
        X_train: Optional[np.ndarray] = None,
    ) -> Dict:
        if method == "lime":
            if X_train is None:
                raise ValueError("X_train required for LIME")
            return self.explain_lime(X_instance, X_train)
        return self.explain_shap(X_instance)

    # ── helpers ───────────────────────────────────────────────────────────────
    @staticmethod
    def _risk_level(prob: float) -> str:
        if prob < 0.3:
            return "low"
        if prob < 0.6:
            return "medium"
        return "high"

    @staticmethod
    def _human_readable(top_features: list, prediction: float) -> str:
        if not top_features:
            return "No explanation available."
        parts = []
        for feat, val in top_features[:3]:
            direction = "increases" if val > 0 else "reduces"
            parts.append(f"{feat} ({direction} risk by {abs(val):.2f})")
        risk = "high" if prediction >= 0.6 else ("medium" if prediction >= 0.3 else "low")
        return f"Risk score {prediction:.2f} ({risk}). Key drivers: {', '.join(parts)}."

    @staticmethod
    def _scalar_value(value: Any, default: float = 0.0) -> float:
        if value is None:
            return default
        if isinstance(value, np.ndarray):
            if value.size == 0:
                return default
            return float(value.reshape(-1)[-1])
        if isinstance(value, (list, tuple)):
            if not value:
                return default
            return PredictionExplainer._scalar_value(value[-1], default)
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _normalize_shap_values(shap_values: Any, feature_count: int) -> np.ndarray:
        if isinstance(shap_values, list):
            if not shap_values:
                return np.zeros((1, feature_count), dtype=float)
            shap_values = shap_values[-1]

        array = np.asarray(shap_values, dtype=float)
        if array.size == 0:
            return np.zeros((1, feature_count), dtype=float)
        if array.ndim == 1:
            return array.reshape(1, -1)
        if array.ndim > 2:
            array = array.reshape(array.shape[0], -1)
        return array

    @staticmethod
    def _resolve_background(X: np.ndarray, background: Optional[np.ndarray]) -> np.ndarray:
        if background is not None and np.asarray(background).size > 0:
            bg = np.asarray(background, dtype=np.float32)
            return bg.reshape(1, -1) if bg.ndim == 1 else bg

        data = np.asarray(X, dtype=np.float32)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        if data.shape[0] > 1:
            return data[:50]

        x = data[0]
        scales = np.array([0.7, 0.85, 1.0, 1.15, 1.3], dtype=np.float32)
        scaled = np.vstack([x * s for s in scales])
        anchors = np.vstack([
            np.zeros_like(x),
            np.full_like(x, 0.5),
            x,
        ])
        bg = np.vstack([anchors, scaled])
        return bg

    @staticmethod
    def _finite_float(value: Any, default: float = 0.0) -> float:
        try:
            num = float(value)
        except (TypeError, ValueError):
            return default
        return num if np.isfinite(num) else default