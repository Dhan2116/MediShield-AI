"""
models/xgb_model.py
XGBoost wrapper that exposes the same get_weights / set_weights interface
as the PyTorch model so it can be used inside the same Flower client.
"""
from __future__ import annotations
from typing import Dict, List
import numpy as np
import pickle
import xgboost as xgb
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from torch.utils.data import DataLoader


class XGBDiseasePredictor:
    def __init__(self, n_estimators: int = 100, max_depth: int = 5, lr: float = 0.1):
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=lr,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
        )
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)
        self._fitted = True

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        probs = self.predict_proba(X)
        preds = (probs >= 0.5).astype(int)
        auc = roc_auc_score(y, probs) if len(set(y)) > 1 else 0.5
        return {
            "accuracy": accuracy_score(y, preds),
            "auc_roc": auc,
            "f1": f1_score(y, preds, zero_division=0),
        }

    # ── Flower-compatible weight interface ────────────────────────────────────
    def get_weights(self) -> List[np.ndarray]:
        """Serialise booster as bytes, wrap in numpy array for Flower transport."""
        data = pickle.dumps(self.model)
        return [np.frombuffer(data, dtype=np.uint8)]

    def set_weights(self, weights: List[np.ndarray]) -> None:
        """Deserialise booster received from the server."""
        data = weights[0].tobytes()
        self.model = pickle.loads(data)
        self._fitted = True