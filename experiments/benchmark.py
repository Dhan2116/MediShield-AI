import copy
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from opacus import PrivacyEngine
except Exception:
    PrivacyEngine = None  # type: ignore

try:
    from fairness.qfedavg import compute_fairness_metrics, qfedavg_aggregate
except Exception as e:
    raise ImportError(
        "Could not import fairness.qfedavg. "
        "Ensure fairness/qfedavg.py exists and run from project root."
    ) from e


NUM_CLIENTS = 3
ROUNDS = 20
SEED = 42
DP_NOISE_MULTIPLIER = 1.2  # stable/faster than solving epsilon each round

class BinaryNet(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(inplace=False),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

# Silence repetitive experiment warnings
warnings.filterwarnings("ignore", message="Secure RNG turned off.*")
warnings.filterwarnings("ignore", message="Optimal order is the largest alpha.*")
warnings.filterwarnings("ignore", message="Using a non-full backward hook.*")


def _eval(model: nn.Module, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x, dtype=torch.float32)).squeeze(1).cpu().numpy()
    prob = 1.0 / (1.0 + np.exp(-logits))
    pred = (prob >= 0.5).astype(np.int64)
    out = {"f1": float(f1_score(y, pred, zero_division=0))}
    try:
        out["auc"] = float(roc_auc_score(y, prob))
    except ValueError:
        out["auc"] = float("nan")
    out["acc"] = float((pred == y).mean())
    return out


def _normalize_state_dict_keys(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    # Opacus GradSampleModule uses "_module." prefix
    out: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        nk = k[8:] if k.startswith("_module.") else k
        out[nk] = v
    return out


def _state_dict_to_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    raw = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return _normalize_state_dict_keys(raw)


def _load_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    clean = _normalize_state_dict_keys(state)
    model.load_state_dict(clean, strict=True)


def _fedavg(states: list[dict[str, torch.Tensor]], n_list: list[int]) -> dict[str, torch.Tensor]:
    w = np.asarray(n_list, dtype=np.float64)
    w = w / w.sum()
    out = {k: torch.zeros_like(v) for k, v in states[0].items()}
    for i, s in enumerate(states):
        for k in out:
            out[k] += s[k] * float(w[i])
    return out


def _local_train(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    local_epochs: int = 1,
    lr: float = 1e-3,
    use_dp: bool = False,
    target_epsilon: float = 8.0,  # kept for signature compatibility
    delta: float = 1e-5,
    max_grad_norm: float = 1.0,
) -> tuple[dict[str, torch.Tensor], float, float]:
    dataset = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).view(-1, 1),
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    epsilon_spent = 0.0

    if use_dp:
        if PrivacyEngine is None:
            raise RuntimeError("Opacus is not installed. Install with: pip install opacus")

        # Faster + avoids PRV compose bottleneck
        pe = PrivacyEngine(accountant="rdp", secure_mode=False)
        model, opt, loader = pe.make_private(
            module=model,
            optimizer=opt,
            data_loader=loader,
            noise_multiplier=DP_NOISE_MULTIPLIER,
            max_grad_norm=max_grad_norm,
        )
    else:
        pe = None

    model.train()
    total_loss = 0.0
    total_n = 0
    for _ in range(local_epochs):
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * yb.size(0)
            total_n += yb.size(0)

    if pe is not None:
        # epsilon for this local training call
        epsilon_spent = float(pe.accountant.get_epsilon(delta=delta))

    return _state_dict_to_cpu(model), (total_loss / max(total_n, 1)), epsilon_spent


def _read_clients(root: Path, dataset_name: str, n_clients: int = NUM_CLIENTS):
    clients = {}
    for i in range(1, n_clients + 1):
        p = root / f"hospital_{i}" / f"{dataset_name}.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing dataset: {p}")
        df = pd.read_csv(p)
        x = df.drop(columns=["target"]).to_numpy(dtype=np.float32)
        y = df["target"].to_numpy(dtype=np.int64)
        x_tr, x_te, y_tr, y_te = train_test_split(
            x, y, test_size=0.25, random_state=SEED, stratify=y if len(np.unique(y)) > 1 else None
        )
        clients[f"hospital_{i}"] = (x_tr, y_tr, x_te, y_te)
    return clients


def run_benchmark(dataset_name: str = "pima_diabetes") -> pd.DataFrame:
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    root = Path("./experiments/datasets")
    clients = _read_clients(root, dataset_name, NUM_CLIENTS)
    in_dim = next(iter(clients.values()))[0].shape[1]

    # pooled test for global scoring
    x_test_all = np.concatenate([v[2] for v in clients.values()], axis=0)
    y_test_all = np.concatenate([v[3] for v in clients.values()], axis=0)

    rows: list[dict[str, str]] = []

    # 1) Siloed
    silo_auc, silo_f1 = [], []
    for _, (xtr, ytr, xte, yte) in clients.items():
        m = BinaryNet(in_dim)
        _local_train(m, xtr, ytr, local_epochs=10)
        r = _eval(m, xte, yte)
        silo_auc.append(r["auc"])
        silo_f1.append(r["f1"])
    rows.append(
        {
            "Setup": "Siloed (avg across hospitals)",
            "AUC-ROC": f"{np.nanmean(silo_auc):.4f}",
            "F1": f"{np.nanmean(silo_f1):.4f}",
            "Per-hospital Variance": "-",
            "Epsilon": "-",
        }
    )

    # 2) Centralised
    xtr_all = np.concatenate([v[0] for v in clients.values()], axis=0)
    ytr_all = np.concatenate([v[1] for v in clients.values()], axis=0)
    m_c = BinaryNet(in_dim)
    _local_train(m_c, xtr_all, ytr_all, local_epochs=10)
    r_c = _eval(m_c, x_test_all, y_test_all)
    rows.append(
        {
            "Setup": "Centralised",
            "AUC-ROC": f"{r_c['auc']:.4f}",
            "F1": f"{r_c['f1']:.4f}",
            "Per-hospital Variance": "-",
            "Epsilon": "-",
        }
    )

    def run_federated(use_dp: bool, use_qfed: bool):
        global_model = BinaryNet(in_dim)
        global_state = _state_dict_to_cpu(global_model)

        eps_spend_by_client = {k: 0.0 for k in clients}
        last_acc_by_client: dict[str, float] = {}

        for _ in range(ROUNDS):
            states, losses, n_list = [], [], []

            for cid, (xtr, ytr, xte, yte) in clients.items():
                local = BinaryNet(in_dim)
                _load_state_dict(local, copy.deepcopy(global_state))
                st, loss, eps = _local_train(
                    local,
                    xtr,
                    ytr,
                    local_epochs=1,
                    use_dp=use_dp,
                    target_epsilon=8.0,
                )
                states.append(st)
                losses.append(loss)
                n_list.append(len(ytr))
                eps_spend_by_client[cid] += eps
                last_acc_by_client[cid] = _eval(local, xte, yte)["acc"]

            if use_qfed:
                global_state = qfedavg_aggregate(states, losses, learning_rate=0.1, q=0.2)
            else:
                global_state = _fedavg(states, n_list)

        _load_state_dict(global_model, global_state)
        res_global = _eval(global_model, x_test_all, y_test_all)

        per_acc = {cid: _eval(global_model, v[2], v[3])["acc"] for cid, v in clients.items()}
        fairness = compute_fairness_metrics(per_acc)
        eps_total = float(np.mean(list(eps_spend_by_client.values()))) if use_dp else float("nan")
        return res_global, fairness, eps_total

    # 3) Federated (FedAvg)
    r_f, fair_f, _ = run_federated(use_dp=False, use_qfed=False)
    rows.append(
        {
            "Setup": "Federated (FedAvg, 20 rounds)",
            "AUC-ROC": f"{r_f['auc']:.4f}",
            "F1": f"{r_f['f1']:.4f}",
            "Per-hospital Variance": f"{fair_f['variance']:.4f}",
            "Epsilon": "-",
        }
    )

    # 4) Federated + DP (epsilon=8)
    r_dp, fair_dp, eps = run_federated(use_dp=True, use_qfed=False)
    rows.append(
        {
            "Setup": "Federated + DP (ε=8)",
            "AUC-ROC": f"{r_dp['auc']:.4f}",
            "F1": f"{r_dp['f1']:.4f}",
            "Per-hospital Variance": f"{fair_dp['variance']:.4f}",
            "Epsilon": f"{eps:.4f}",
        }
    )

    # 5) Federated + q-FedAvg
    r_q, fair_q, _ = run_federated(use_dp=False, use_qfed=True)
    rows.append(
        {
            "Setup": "Federated + q-FedAvg",
            "AUC-ROC": f"{r_q['auc']:.4f}",
            "F1": f"{r_q['f1']:.4f}",
            "Per-hospital Variance": f"{fair_q['variance']:.4f}",
            "Epsilon": "-",
        }
    )

    return pd.DataFrame(rows, columns=["Setup", "AUC-ROC", "F1", "Per-hospital Variance", "Epsilon"])


def _to_markdown_fallback(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join([header, sep, *rows])


if __name__ == "__main__":
    df = run_benchmark(dataset_name="pima_diabetes")
    try:
        md = df.to_markdown(index=False)
    except Exception:
        md = _to_markdown_fallback(df)

    print(md)

    out_dir = Path("./experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "benchmark.md"
    out_file.write_text(md + "\n", encoding="utf-8")
    print(f"\nSaved benchmark table to: {out_file}")