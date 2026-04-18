"""
models/personalized.py
pFedMe: each hospital keeps a global backbone (shared) and a local head (private).
The global backbone is updated via FL; the local head is fine-tuned only on local data.
"""
from __future__ import annotations
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from models.base_model import evaluate


class PersonalizedPredictor(nn.Module):
    """
    Global backbone (3 shared layers) + local head (1 private layer).
    Only backbone weights travel over the network.
    """
    def __init__(self, feature_dim: int = 15):
        super().__init__()
        # Shared — sent to/from FL server
        self.backbone = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        # Local — stays on hospital device
        self.local_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.local_head(features)

    def get_backbone_weights(self) -> List:
        return [p.detach().cpu().numpy() for p in self.backbone.parameters()]

    def set_backbone_weights(self, weights: List) -> None:
        with torch.no_grad():
            for param, w in zip(self.backbone.parameters(), weights):
                param.copy_(torch.from_numpy(w))


def fine_tune_local_head(
    model: PersonalizedPredictor,
    loader: DataLoader,
    device: torch.device,
    epochs: int = 5,
    lr: float = 1e-3,
) -> Dict[str, float]:
    """Fine-tune only the local head on local hospital data."""
    # Freeze backbone
    for p in model.backbone.parameters():
        p.requires_grad_(False)
    for p in model.local_head.parameters():
        p.requires_grad_(True)

    optimizer = torch.optim.Adam(model.local_head.parameters(), lr=lr)
    criterion = nn.BCELoss()
    model.to(device)
    model.train()

    for _ in range(epochs):
        for X, y in loader:
            X, y = X.to(device), y.to(device).float()
            optimizer.zero_grad()
            pred = model(X).squeeze()
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()

    # Unfreeze backbone for next round
    for p in model.backbone.parameters():
        p.requires_grad_(True)

    return evaluate(model, loader, device)