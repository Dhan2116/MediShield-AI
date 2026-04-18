import argparse
from collections import OrderedDict
from pathlib import Path
from typing import Any

import flwr as fl
import numpy as np
import pandas as pd
import torch
from opacus import PrivacyEngine
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class HospitalClient(fl.client.NumPyClient):
    """Flower NumPyClient with DP training via Opacus."""

    def __init__(
        self,
        hospital_id: str,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epsilon: float,
        delta: float,
        max_grad_norm: float,
        local_epochs: int,
    ) -> None:
        self.hospital_id = hospital_id
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.target_epsilon = float(epsilon)
        self.delta = float(delta)
        self.max_grad_norm = float(max_grad_norm)
        self.local_epochs = int(local_epochs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def get_parameters(self, config: dict[str, Any]) -> list[np.ndarray]:
        """Return local model weights as NumPy arrays."""
        return [v.detach().cpu().numpy() for _, v in self.model.state_dict().items()]

    def set_parameters(self, parameters: list[np.ndarray]) -> None:
        """Load server weights into local model."""
        keys = list(self.model.state_dict().keys())
        state_dict = OrderedDict(
            {k: torch.tensor(v, device=self.device) for k, v in zip(keys, parameters)}
        )
        self.model.load_state_dict(state_dict, strict=True)

    def fit(
        self, parameters: list[np.ndarray], config: dict[str, Any]
    ) -> tuple[list[np.ndarray], int, dict[str, float]]:
        """
        Local DP training round:
        - load server weights
        - train for local_epochs (default 3) with Adam
        - apply Opacus PrivacyEngine
        - compute epsilon spent
        """
        self.set_parameters(parameters)
        self.model.train()

        local_epochs = int(config.get("local_epochs", self.local_epochs))
        lr = float(config.get("lr", 1e-3))

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        privacy_engine = PrivacyEngine()
        self.model, optimizer, private_loader = privacy_engine.make_private_with_epsilon(
            module=self.model,
            optimizer=optimizer,
            data_loader=self.train_loader,
            epochs=local_epochs,
            target_epsilon=self.target_epsilon,
            target_delta=self.delta,
            max_grad_norm=self.max_grad_norm,
        )

        total_loss = 0.0
        total_samples = 0

        for _ in range(local_epochs):
            for x, y in private_loader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                logits = self.model(x)
                loss = criterion(logits, y)
                loss.backward()

                # Explicit clipping (Opacus also performs clipping internally)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                optimizer.step()

                bs = y.size(0)
                total_loss += loss.item() * bs
                total_samples += bs

        train_loss = total_loss / max(total_samples, 1)
        epsilon_spent = float(privacy_engine.get_epsilon(delta=self.delta))

        return self.get_parameters({}), total_samples, {
            "epsilon": epsilon_spent,
            "epsilon_spent": epsilon_spent,
            "loss": float(train_loss),
        }

    def evaluate(
        self, parameters: list[np.ndarray], config: dict[str, Any]
    ) -> tuple[float, int, dict[str, float]]:
        """Evaluate local model on validation data."""
        self.set_parameters(parameters)
        self.model.eval()

        criterion = nn.CrossEntropyLoss()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for x, y in self.val_loader:
                x, y = x.to(self.device), y.to(self.device)
                logits = self.model(x)
                loss = criterion(logits, y)

                bs = y.size(0)
                total_loss += loss.item() * bs
                total_correct += (logits.argmax(dim=1) == y).sum().item()
                total_samples += bs

        avg_loss = total_loss / max(total_samples, 1)
        acc = total_correct / max(total_samples, 1)
        return float(avg_loss), total_samples, {"accuracy": float(acc)}


def build_model_and_loaders(args: argparse.Namespace) -> tuple[nn.Module, DataLoader, DataLoader]:
    """
    Expected files under --data-path:
      - train.csv and val.csv, or
      - data.csv (will be split 80/20)
    Target column auto-detected from: target, label, y, outcome, class.
    """
    data_dir = Path(args.data_path)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data path not found: {data_dir}")

    train_file = data_dir / "train.csv"
    val_file = data_dir / "val.csv"
    all_file = data_dir / "data.csv"

    if train_file.exists() and val_file.exists():
        train_df = pd.read_csv(train_file)
        val_df = pd.read_csv(val_file)
    elif all_file.exists():
        df = pd.read_csv(all_file)
        idx = np.random.RandomState(42).permutation(len(df))
        split = int(0.8 * len(df))
        train_df = df.iloc[idx[:split]].reset_index(drop=True)
        val_df = df.iloc[idx[split:]].reset_index(drop=True)
    else:
        # Fallback: use first CSV found in folder
        csv_files = sorted(data_dir.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV files found in {data_dir}. "
                "Expected train.csv+val.csv, data.csv, or any *.csv file."
            )
        df = pd.read_csv(csv_files[0])
        idx = np.random.RandomState(42).permutation(len(df))
        split = int(0.8 * len(df))
        train_df = df.iloc[idx[:split]].reset_index(drop=True)
        val_df = df.iloc[idx[split:]].reset_index(drop=True)

    target_candidates = ["target", "label", "y", "outcome", "class"]
    target_col = next((c for c in target_candidates if c in train_df.columns), None)
    if target_col is None:
        raise ValueError(
            f"Could not find target column in data. Tried: {target_candidates}"
        )

    # Keep only numeric features
    x_train_df = train_df.drop(columns=[target_col]).select_dtypes(include=[np.number]).copy()
    x_val_df = val_df.drop(columns=[target_col]).select_dtypes(include=[np.number]).copy()

    if x_train_df.shape[1] == 0:
        raise ValueError("No numeric feature columns found.")

    y_train = train_df[target_col].astype(int).to_numpy()
    y_val = val_df[target_col].astype(int).to_numpy()

    # Standardize with train stats
    mu = x_train_df.mean(axis=0)
    sigma = x_train_df.std(axis=0).replace(0, 1.0)
    x_train = ((x_train_df - mu) / sigma).to_numpy(dtype=np.float32)
    x_val = ((x_val_df - mu) / sigma).to_numpy(dtype=np.float32)

    train_ds = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    val_ds = TensorDataset(
        torch.tensor(x_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long),
    )

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    in_dim = x_train.shape[1]
    num_classes = int(max(np.max(y_train), np.max(y_val)) + 1)

    model = nn.Sequential(
        nn.Linear(in_dim, 64),
        nn.ReLU(),
        nn.Linear(64, num_classes),
    )

    return model, train_loader, val_loader


def main() -> None:
    parser = argparse.ArgumentParser(description="Flower hospital client with Opacus DP.")
    parser.add_argument("--server-address", type=str, default="127.0.0.1:8080")
    parser.add_argument("--hospital-id", type=str, required=True)
    parser.add_argument("--data-path", type=str, required=True)  # <-- add this
    parser.add_argument("--epsilon", type=float, default=3.0)
    parser.add_argument("--delta", type=float, default=1e-5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--local-epochs", type=int, default=3)
    args = parser.parse_args()

    model, train_loader, val_loader = build_model_and_loaders(args)

    client = HospitalClient(
        hospital_id=args.hospital_id,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epsilon=args.epsilon,
        delta=args.delta,
        max_grad_norm=args.max_grad_norm,
        local_epochs=args.local_epochs,
    )

    fl.client.start_client(
        server_address=args.server_address,
        client=client.to_client(),
    )


if __name__ == "__main__":
    main()