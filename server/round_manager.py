import argparse
import copy
import os
import warnings
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

warnings.filterwarnings("ignore", message=".*Pydantic V1 style.*")
warnings.filterwarnings("ignore", message=".*Support for class-based `config` is deprecated.*")

import flwr as fl
import mlflow
import numpy as np
import torch
from dotenv import load_dotenv
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning, module="mlflow")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="pydantic")
warnings.filterwarnings("ignore", message=".*Pydantic V1 style.*")
warnings.filterwarnings("ignore", message=".*Support for class-based config is deprecated.*")

from aggregator import FederatedAggregator
from privacy_accountant import PrivacyAccountant


def _configure_mlflow_tracking() -> str:
    """Configure MLflow tracking URI with local-friendly fallbacks."""
    raw_uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    tracking_uri = raw_uri.strip() or "file:./mlruns"

    parsed = urlparse(tracking_uri)
    if parsed.scheme in {"http", "https"} and parsed.hostname:
        hostname = parsed.hostname.strip().lower()
        # Docker-compose defaults often use 'mlflow'; switch for local execution.
        if hostname == "mlflow":
            fallback_http = f"{parsed.scheme}://127.0.0.1:{parsed.port or 5000}"
            print(
                f"[mlflow] Hostname '{parsed.hostname}' is Docker-specific; "
                f"using {fallback_http} for local run."
            )
            tracking_uri = fallback_http

    mlflow.set_tracking_uri(tracking_uri)

    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "fl-healthcare")
    try:
        mlflow.set_experiment(experiment_name)
    except Exception as exc:
        local_fallback = "file:./mlruns"
        print(
            f"[mlflow] Failed to connect to tracking URI '{tracking_uri}' ({exc}). "
            f"Falling back to {local_fallback}."
        )
        mlflow.set_tracking_uri(local_fallback)
        mlflow.set_experiment(experiment_name)
        tracking_uri = local_fallback

    return tracking_uri


class CustomAggregationStrategy(fl.server.strategy.FedAvg):
    """FedAvg-based Flower strategy with custom server-side aggregation."""

    def __init__(
        self,
        aggregation_name: str,
        privacy_accountant: PrivacyAccountant,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.aggregation_name = aggregation_name.lower()
        self.privacy_accountant = privacy_accountant
        self._server_state: dict[str, torch.Tensor] | None = None

        if self.aggregation_name not in {"fedavg", "qfedavg", "scaffold", "fltrust"}:
            raise ValueError(f"Unsupported strategy: {self.aggregation_name}")

        os.makedirs("./checkpoints", exist_ok=True)

    @staticmethod
    def _to_state_dict(arrays: list[np.ndarray]) -> dict[str, torch.Tensor]:
        return {f"p{i}": torch.tensor(a) for i, a in enumerate(arrays)}

    @staticmethod
    def _to_ndarrays(state_dict: dict[str, torch.Tensor]) -> list[np.ndarray]:
        keys = sorted(state_dict.keys(), key=lambda x: int(x[1:]))
        return [state_dict[k].detach().cpu().numpy() for k in keys]

    @staticmethod
    def _print_round_summary(round_n: int, rows: list[tuple[str, float, float]]) -> None:
        print(f"\nRound {round_n} summary")
        print("-" * 46)
        print(f"{'Client':<14}{'Accuracy':<16}{'Epsilon Spent':<16}")
        print("-" * 46)
        for cid, acc, eps in rows:
            print(f"{cid:<14}{acc:<16.6f}{eps:<16.6f}")
        print("-" * 46)

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        weights_list: list[dict[str, torch.Tensor]] = []
        num_samples_list: list[int] = []
        loss_list: list[float] = []
        trust_scores: list[float] = []
        round_rows: list[tuple[str, float, float]] = []

        weighted_acc_sum = 0.0
        sample_sum = 0.0

        for client_proxy, fit_res in results:
            arrays = parameters_to_ndarrays(fit_res.parameters)
            state_dict = self._to_state_dict(arrays)

            weights_list.append(state_dict)
            num_samples_list.append(int(fit_res.num_examples))

            metrics = fit_res.metrics or {}
            loss_val = float(metrics.get("loss", 1.0))
            acc_val = float(metrics.get("accuracy", 0.0))
            trust_val = float(metrics.get("trust_score", 1.0))
            eps_spent = float(metrics.get("epsilon_spent", 0.0))
            dlt_spent = float(metrics.get("delta_spent", 0.0))

            loss_list.append(loss_val)
            trust_scores.append(trust_val)

            self.privacy_accountant.record_round(client_proxy.cid, eps_spent, dlt_spent)
            round_rows.append((client_proxy.cid, acc_val, eps_spent))

            weighted_acc_sum += acc_val * float(fit_res.num_examples)
            sample_sum += float(fit_res.num_examples)

            mlflow.log_metric(f"client_{client_proxy.cid}_accuracy", acc_val, step=server_round)
            mlflow.log_metric(f"client_{client_proxy.cid}_loss", loss_val, step=server_round)

        if self._server_state is None:
            self._server_state = copy.deepcopy(weights_list[0])

        if self.aggregation_name == "fedavg":
            aggregated = FederatedAggregator.fedavg(weights_list, num_samples_list)
        elif self.aggregation_name == "qfedavg":
            aggregated = FederatedAggregator.qfedavg(weights_list, loss_list, q=0.2)
        elif self.aggregation_name == "scaffold":
            zero_control = [{k: torch.zeros_like(v) for k, v in w.items()} for w in weights_list]
            global_control = {k: torch.zeros_like(v) for k, v in self._server_state.items()}
            aggregated = FederatedAggregator.scaffold(weights_list, zero_control, global_control)
        else:  # fltrust
            aggregated = FederatedAggregator.fltrust(
                weights_list=weights_list,
                server_weights=self._server_state,
                trust_scores=trust_scores,
            )

        self._server_state = copy.deepcopy(aggregated)

        agg_acc = weighted_acc_sum / sample_sum if sample_sum > 0 else 0.0
        mlflow.log_metric("aggregate_accuracy", agg_acc, step=server_round)
        mlflow.log_metric("server_round", float(server_round), step=server_round)

        checkpoint_path = f"./checkpoints/round_{server_round}.pt"
        torch.save(aggregated, checkpoint_path)

        self._print_round_summary(server_round, round_rows)

        aggregated_parameters = ndarrays_to_parameters(self._to_ndarrays(aggregated))
        return aggregated_parameters, {"aggregate_accuracy": agg_acc}


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Flower FL server with custom aggregation.")
    parser.add_argument("--strategy", type=str, default=None, choices=["fedavg", "qfedavg", "scaffold", "fltrust"])
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--min-clients", type=int, default=3)
    parser.add_argument("--server-address", type=str, default=None)
    args = parser.parse_args()

    strategy_name = (args.strategy or os.getenv("FL_STRATEGY", "fedavg")).lower()
    num_rounds = args.rounds if args.rounds is not None else int(os.getenv("NUM_ROUNDS", "5"))
    min_clients = max(3, int(args.min_clients))

    epsilon_budget = float(os.getenv("DP_EPSILON_BUDGET", "10.0"))
    delta_budget = float(os.getenv("DP_DELTA_BUDGET", "1e-5"))
    privacy_accountant = PrivacyAccountant(
        epsilon_budget=epsilon_budget,
        delta=delta_budget,
        num_rounds=num_rounds,
    )

    active_tracking_uri = _configure_mlflow_tracking()

    server_address = (
        args.server_address
        or os.getenv("FL_SERVER_ADDRESS")
        or os.getenv("FLOWER_SERVER_ADDRESS")
        or "0.0.0.0:8080"
    )

    strategy = CustomAggregationStrategy(
        aggregation_name=strategy_name,
        privacy_accountant=privacy_accountant,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
    )

    with mlflow.start_run(run_name=f"{strategy_name}-server-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"):
        mlflow.log_params(
            {
                "strategy": strategy_name,
                "num_rounds": num_rounds,
                "min_available_clients": min_clients,
                "mlflow_tracking_uri": active_tracking_uri,
            }
        )
        fl.server.start_server(
            server_address=server_address,
            config=fl.server.ServerConfig(num_rounds=num_rounds),
            strategy=strategy,
        )


if __name__ == "__main__":
    main()