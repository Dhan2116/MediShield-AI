"""
models/lstm_model.py
LSTM for time-series vital signs (e.g. hourly BP, glucose, SpO2).
Input shape: (batch, seq_len, num_features)
"""
from __future__ import annotations
import torch
import torch.nn as nn
from typing import Dict
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score


class VitalsLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_dim)
        _, (h_n, _) = self.lstm(x)
        out = h_n[-1]                  # last layer hidden state
        return self.classifier(out)


def evaluate_lstm(
    model: VitalsLSTM,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    all_probs, all_labels = [], []
    total_loss, n = 0.0, 0
    criterion = nn.BCELoss()

    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device).float()
            prob = model(X).squeeze()
            loss = criterion(prob, y)
            total_loss += loss.item()
            n += 1
            all_probs.extend(prob.cpu().numpy().tolist())
            all_labels.extend(y.cpu().numpy().tolist())

    preds = [1 if p >= 0.5 else 0 for p in all_probs]
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.5
    return {
        "loss": total_loss / max(n, 1),
        "accuracy": accuracy_score(all_labels, preds),
        "auc_roc": auc,
        "f1": f1_score(all_labels, preds, zero_division=0),
    }