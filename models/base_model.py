"""
models/base_model.py
PyTorch MLP for binary disease risk prediction.
Compatible with Opacus (no in-place ops, GroupNorm instead of BatchNorm).
"""
from __future__ import annotations
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score


class DiseasePredictor(nn.Module):
    """
    3-hidden-layer MLP: input → 256 → 128 → 64 → 1 (sigmoid).
    Uses GroupNorm (Opacus-compatible) and Dropout for regularisation.
    """
    def __init__(self, feature_dim: int = 15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.GroupNorm(num_groups=32, num_channels=256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.GroupNorm(num_groups=16, num_channels=128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.GroupNorm(num_groups=8, num_channels=64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss, n = 0.0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device).float()
        optimizer.zero_grad()
        pred = model(X).squeeze()
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n += 1
    return total_loss / max(n, 1)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    all_preds, all_probs, all_labels = [], [], []
    criterion = nn.BCELoss()
    total_loss, n = 0.0, 0

    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device).float()
            prob = model(X).squeeze()
            loss = criterion(prob, y)
            total_loss += loss.item()
            n += 1
            pred = (prob >= 0.5).long().cpu().numpy()
            all_preds.extend(pred.tolist())
            all_probs.extend(prob.cpu().numpy().tolist())
            all_labels.extend(y.cpu().numpy().tolist())

    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.5
    return {
        "loss": total_loss / max(n, 1),
        "accuracy": accuracy_score(all_labels, all_preds),
        "auc_roc": auc,
        "f1": f1_score(all_labels, all_preds, zero_division=0),
    }