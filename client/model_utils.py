"""
client/model_utils.py
Serialise / deserialise model weights for Flower transport.
"""
from __future__ import annotations
from pathlib import Path
from typing import List
import numpy as np
import torch
import torch.nn as nn


def get_weights(model: nn.Module) -> List[np.ndarray]:
    return [val.cpu().numpy() for val in model.state_dict().values()]


def set_weights(model: nn.Module, weights: List[np.ndarray]) -> None:
    state = {k: torch.tensor(v) for k, v in zip(model.state_dict().keys(), weights)}
    model.load_state_dict(state, strict=True)


def save_model(model: nn.Module, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"[model_utils] Saved → {path}")


def load_model(model: nn.Module, path: str) -> nn.Module:
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


def weights_to_numpy(model: nn.Module) -> List[np.ndarray]:
    return [p.detach().cpu().numpy() for p in model.parameters()]


def numpy_to_weights(model: nn.Module, arrays: List[np.ndarray]) -> None:
    with torch.no_grad():
        for param, arr in zip(model.parameters(), arrays):
            param.copy_(torch.from_numpy(arr))