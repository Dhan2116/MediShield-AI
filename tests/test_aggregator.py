import numpy as np
import torch

try:
    from server.aggregator import FederatedAggregator
except Exception:
    from aggregator import FederatedAggregator  # type: ignore


def _state(val: torch.Tensor) -> dict[str, torch.Tensor]:
    return {"w": val.clone()}


def test_fedavg_equal_weights() -> None:
    torch.manual_seed(42)
    w1 = torch.randn(100, 50)
    w2 = torch.randn(100, 50)
    w3 = torch.randn(100, 50)

    out = FederatedAggregator.fedavg(
        weights_list=[_state(w1), _state(w2), _state(w3)],
        num_samples_list=[100, 100, 100],
    )

    expected = (w1 + w2 + w3) / 3.0
    assert torch.allclose(out["w"], expected, atol=1e-4)


def test_fedavg_weighted() -> None:
    large = torch.full((100, 50), 10.0)
    small1 = torch.zeros(100, 50)
    small2 = torch.full((100, 50), -10.0)

    out = FederatedAggregator.fedavg(
        weights_list=[_state(large), _state(small1), _state(small2)],
        num_samples_list=[1000, 100, 100],
    )

    expected = torch.full((100, 50), 7.5)  # (1000*10 + 100*0 + 100*(-10)) / 1200
    assert torch.allclose(out["w"], expected, atol=1e-4)


def test_qfedavg_fairness() -> None:
    low_loss_client = torch.zeros(100, 50)
    high_loss_client = torch.ones(100, 50)

    losses = [0.01, 1.0]
    q = 0.2
    out = FederatedAggregator.qfedavg(
        weights_list=[_state(low_loss_client), _state(high_loss_client)],
        loss_list=losses,
        q=q,
    )

    raw = np.power(np.asarray(losses, dtype=np.float64), q)
    coeffs = raw / raw.sum()
    expected = low_loss_client * coeffs[0] + high_loss_client * coeffs[1]

    assert coeffs[1] > coeffs[0]  # high-loss client gets higher weight
    assert torch.allclose(out["w"], expected, atol=1e-4)


def test_fltrust_rejects_poisoned() -> None:
    server = torch.zeros(100, 50)

    honest1 = torch.ones(100, 50)
    honest2 = torch.ones(100, 50) * 1.1
    poisoned = -torch.ones(100, 50)  # inverted update

    out = FederatedAggregator.fltrust(
        weights_list=[_state(honest1), _state(honest2), _state(poisoned)],
        server_weights=_state(server),
        trust_scores=[1.0, 1.0, 1.0],
    )

    # Recompute FLTrust cosine-based coefficients to validate poisoned ~ zero weight.
    updates = [honest1 - server, honest2 - server, poisoned - server]
    g_server = sum(updates) / 3.0
    g_server_vec = g_server.reshape(-1)
    s_norm = torch.norm(g_server_vec) + 1e-12

    cos = []
    for g in updates:
        gv = g.reshape(-1)
        c = torch.dot(gv, g_server_vec) / ((torch.norm(gv) + 1e-12) * s_norm)
        cos.append(max(0.0, float(c.item())))
    coeffs = np.asarray(cos, dtype=np.float64)
    coeffs = coeffs / coeffs.sum()

    assert coeffs[2] < 1e-6  # poisoned client gets near-zero trust
    expected = honest1 * coeffs[0] + honest2 * coeffs[1] + poisoned * coeffs[2]
    assert torch.allclose(out["w"], expected, atol=1e-4)


def test_aggregation_preserves_shape() -> None:
    torch.manual_seed(7)
    w1 = torch.randn(100, 50)
    w2 = torch.randn(100, 50)
    w3 = torch.randn(100, 50)

    weights = [_state(w1), _state(w2), _state(w3)]
    server = _state(torch.zeros(100, 50))

    out_fedavg = FederatedAggregator.fedavg(weights, [10, 20, 30])
    out_qfedavg = FederatedAggregator.qfedavg(weights, [0.2, 0.8, 1.2], q=0.2)

    controls = [{"w": torch.zeros_like(w1)}, {"w": torch.zeros_like(w2)}, {"w": torch.zeros_like(w3)}]
    global_control = {"w": torch.zeros_like(w1)}
    out_scaffold = FederatedAggregator.scaffold(weights, controls, global_control)

    out_fltrust = FederatedAggregator.fltrust(weights, server, [1.0, 1.0, 1.0])

    assert out_fedavg["w"].shape == w1.shape
    assert out_qfedavg["w"].shape == w1.shape
    assert out_scaffold["w"].shape == w1.shape
    assert out_fltrust["w"].shape == w1.shape