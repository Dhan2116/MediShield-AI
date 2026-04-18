from dataclasses import dataclass, field
from datetime import datetime, timezone
import warnings


@dataclass
class RoundSpend:
    """Single DP spend record for one training round."""
    timestamp: str
    epsilon_spent: float
    delta_spent: float


@dataclass
class ClientDPState:
    """Per-client DP budget tracking state."""
    epsilon_budget: float
    delta_budget: float
    epsilon_used: float = 0.0
    delta_used: float = 0.0
    rounds: list[RoundSpend] = field(default_factory=list)

    @property
    def epsilon_remaining(self) -> float:
        return self.epsilon_budget - self.epsilon_used

    @property
    def delta_remaining(self) -> float:
        return self.delta_budget - self.delta_used

    @property
    def exhausted(self) -> bool:
        return self.epsilon_used > self.epsilon_budget or self.delta_used > self.delta_budget

    @property
    def near_exhaustion(self) -> bool:
        # Within 10% remaining on either epsilon or delta
        eps_near = self.epsilon_remaining <= 0.1 * self.epsilon_budget
        dlt_near = self.delta_remaining <= 0.1 * self.delta_budget
        return eps_near or dlt_near


class PrivacyAccountant:
    """Tracks per-client differential privacy budget usage and audit history."""

    def __init__(self, epsilon_budget: float, delta: float, num_rounds: int) -> None:
        if epsilon_budget <= 0:
            raise ValueError("epsilon_budget must be > 0.")
        if delta <= 0:
            raise ValueError("delta must be > 0.")
        if num_rounds <= 0:
            raise ValueError("num_rounds must be > 0.")

        self.epsilon_budget = float(epsilon_budget)
        self.delta_budget = float(delta)
        self.num_rounds = int(num_rounds)
        self.history: dict[str, ClientDPState] = {}

    def _get_or_create_client(self, client_id: str) -> ClientDPState:
        if not client_id:
            raise ValueError("client_id must be a non-empty string.")
        if client_id not in self.history:
            self.history[client_id] = ClientDPState(
                epsilon_budget=self.epsilon_budget,
                delta_budget=self.delta_budget,
            )
        return self.history[client_id]

    def record_round(self, client_id: str, epsilon_spent: float, delta_spent: float) -> None:
        """Logs DP spend for a client in one federated round."""
        if epsilon_spent < 0 or delta_spent < 0:
            raise ValueError("epsilon_spent and delta_spent must be non-negative.")

        client = self._get_or_create_client(client_id)
        ts = datetime.now(timezone.utc).isoformat()

        client.rounds.append(
            RoundSpend(
                timestamp=ts,
                epsilon_spent=float(epsilon_spent),
                delta_spent=float(delta_spent),
            )
        )
        client.epsilon_used += float(epsilon_spent)
        client.delta_used += float(delta_spent)

        if client.near_exhaustion and not client.exhausted:
            warnings.warn(
                f"Client '{client_id}' is within 10% of DP budget.",
                RuntimeWarning,
                stacklevel=2,
            )

    def get_remaining_budget(self, client_id: str) -> dict[str, float | bool]:
        """Returns remaining epsilon/delta and status for one client."""
        client = self._get_or_create_client(client_id)
        return {
            "epsilon_remaining": client.epsilon_remaining,
            "delta_remaining": client.delta_remaining,
            "epsilon_used": client.epsilon_used,
            "delta_used": client.delta_used,
            "exhausted": client.exhausted,
            "near_exhaustion": client.near_exhaustion,
            "rounds_logged": len(client.rounds),
        }

    def is_budget_exhausted(self, client_id: str) -> bool:
        """Returns True if client exceeded epsilon or delta budget."""
        client = self._get_or_create_client(client_id)
        return client.exhausted

    def get_all_budgets(self) -> dict[str, dict[str, float | bool]]:
        """Returns budget status for all tracked clients."""
        return {cid: self.get_remaining_budget(cid) for cid in self.history}

    def export_audit_report(self) -> dict[str, dict]:
        """Returns full per-client audit trail including timestamped round logs."""
        report: dict[str, dict] = {}
        for cid, client in self.history.items():
            report[cid] = {
                "budget": {
                    "epsilon_budget": client.epsilon_budget,
                    "delta_budget": client.delta_budget,
                },
                "usage": {
                    "epsilon_used": client.epsilon_used,
                    "delta_used": client.delta_used,
                    "epsilon_remaining": client.epsilon_remaining,
                    "delta_remaining": client.delta_remaining,
                    "exhausted": client.exhausted,
                    "near_exhaustion": client.near_exhaustion,
                },
                "rounds": [
                    {
                        "timestamp": r.timestamp,
                        "epsilon_spent": r.epsilon_spent,
                        "delta_spent": r.delta_spent,
                    }
                    for r in client.rounds
                ],
            }
        return report