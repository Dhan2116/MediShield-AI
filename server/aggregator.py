import copy
import numpy as np
import torch


class FederatedAggregator:
    """Federated aggregation utilities for common FL server-side strategies."""

    @staticmethod
    def _validate_inputs(weights_list: list[dict[str, torch.Tensor]]) -> None:
        if len(weights_list) == 0:
            raise ValueError("weights_list must not be empty.")
        ref_keys = set(weights_list[0].keys())
        for i, w in enumerate(weights_list):
            if set(w.keys()) != ref_keys:
                raise ValueError(f"Client state_dict keys mismatch at index {i}.")

    @staticmethod
    def _zero_like_state_dict(
        state_dict: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        return {k: torch.zeros_like(v) for k, v in state_dict.items()}

    @staticmethod
    def _weighted_sum(
        weights_list: list[dict[str, torch.Tensor]],
        coeffs: np.ndarray,
    ) -> dict[str, torch.Tensor]:
        out = FederatedAggregator._zero_like_state_dict(weights_list[0])
        for i, client_w in enumerate(weights_list):
            c = float(coeffs[i])
            for k in out:
                out[k] += client_w[k] * c
        return out

    @staticmethod
    def fedavg(
        weights_list: list[dict[str, torch.Tensor]],
        num_samples_list: list[int],
    ) -> dict[str, torch.Tensor]:
        """
        Standard FedAvg aggregation.

        Args:
            weights_list: Client model state_dicts.
            num_samples_list: Number of local samples per client.

        Returns:
            Aggregated global model state_dict.
        """
        FederatedAggregator._validate_inputs(weights_list)
        if len(weights_list) != len(num_samples_list):
            raise ValueError("weights_list and num_samples_list must have same length.")

        samples = np.asarray(num_samples_list, dtype=np.float64)
        if np.any(samples < 0):
            raise ValueError("num_samples_list must contain non-negative values.")
        total = samples.sum()
        if total <= 0:
            raise ValueError("Sum of num_samples_list must be positive.")

        coeffs = samples / total
        return FederatedAggregator._weighted_sum(weights_list, coeffs)

    @staticmethod
    def qfedavg(
        weights_list: list[dict[str, torch.Tensor]],
        loss_list: list[float],
        q: float = 0.2,
    ) -> dict[str, torch.Tensor]:
        """
        q-FedAvg fairness-aware aggregation.

        Clients with higher loss get larger aggregation weight:
            alpha_i ∝ (loss_i + eps)^q, q > 0

        Args:
            weights_list: Client model state_dicts.
            loss_list: Per-client training losses.
            q: Fairness exponent (default 0.2).

        Returns:
            Aggregated global model state_dict.
        """
        FederatedAggregator._validate_inputs(weights_list)
        if len(weights_list) != len(loss_list):
            raise ValueError("weights_list and loss_list must have same length.")
        if q < 0:
            raise ValueError("q must be non-negative.")

        losses = np.asarray(loss_list, dtype=np.float64)
        eps = 1e-12
        losses = np.maximum(losses, 0.0)

        raw = np.power(losses + eps, q)
        total = raw.sum()
        if total <= 0:
            raw = np.ones_like(raw, dtype=np.float64)
            total = raw.sum()

        coeffs = raw / total
        return FederatedAggregator._weighted_sum(weights_list, coeffs)

    @staticmethod
    def scaffold(
        weights_list: list[dict[str, torch.Tensor]],
        control_variates: list[dict[str, torch.Tensor]],
        global_control: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """
        SCAFFOLD-style aggregation with control-variate drift correction.

        Uses corrected client models:
            w_i_corrected = w_i - (c_i - c)

        where c_i is client control variate and c is global control variate.

        Args:
            weights_list: Client model state_dicts.
            control_variates: Client control variates (same keys/shapes as weights).
            global_control: Server/global control variate.

        Returns:
            Drift-corrected aggregated global model state_dict.
        """
        FederatedAggregator._validate_inputs(weights_list)
        if len(weights_list) != len(control_variates):
            raise ValueError("weights_list and control_variates must have same length.")

        ref_keys = set(weights_list[0].keys())
        if set(global_control.keys()) != ref_keys:
            raise ValueError("global_control keys must match model keys.")

        for i, c_i in enumerate(control_variates):
            if set(c_i.keys()) != ref_keys:
                raise ValueError(f"control_variates keys mismatch at index {i}.")

        corrected = []
        for i, w_i in enumerate(weights_list):
            c_i = control_variates[i]
            w_corr = {}
            for k in w_i:
                w_corr[k] = w_i[k] - (c_i[k] - global_control[k])
            corrected.append(w_corr)

        coeffs = np.ones(len(corrected), dtype=np.float64) / float(len(corrected))
        return FederatedAggregator._weighted_sum(corrected, coeffs)

    @staticmethod
    def fltrust(
        weights_list: list[dict[str, torch.Tensor]],
        server_weights: dict[str, torch.Tensor],
        trust_scores: list[float],
    ) -> dict[str, torch.Tensor]:
        """
        FLTrust-style Byzantine-robust aggregation.

        Computes client updates relative to server model, derives cosine-similarity
        trust weights against the server direction, applies ReLU, then combines with
        provided trust_scores:

            final_trust_i = relu(cos(g_i, g_server)) * max(trust_scores_i, 0)

        If all final trust values are zero, falls back to equal weighting.

        Args:
            weights_list: Client model state_dicts.
            server_weights: Current server/global model state_dict.
            trust_scores: External trust priors per client.

        Returns:
            Trust-weighted aggregated global model state_dict.
        """
        FederatedAggregator._validate_inputs(weights_list)
        if len(weights_list) != len(trust_scores):
            raise ValueError("weights_list and trust_scores must have same length.")
        if set(server_weights.keys()) != set(weights_list[0].keys()):
            raise ValueError("server_weights keys must match model keys.")

        # Build client updates g_i = w_i - w_server.
        client_updates = []
        for w_i in weights_list:
            g_i = {}
            for k in w_i:
                g_i[k] = w_i[k] - server_weights[k]
            client_updates.append(g_i)

        # Proxy server direction g_server = mean(client updates).
        g_server = FederatedAggregator._zero_like_state_dict(server_weights)
        n = float(len(client_updates))
        for g_i in client_updates:
            for k in g_server:
                g_server[k] += g_i[k] / n

        # Flatten helpers for cosine similarity.
        def flatten_state(sd: dict[str, torch.Tensor]) -> torch.Tensor:
            return torch.cat([v.reshape(-1) for v in sd.values()])

        g_server_vec = flatten_state(g_server)
        server_norm = torch.norm(g_server_vec) + 1e-12

        ext_trust = np.asarray(trust_scores, dtype=np.float64)
        ext_trust = np.maximum(ext_trust, 0.0)

        cos_trust = []
        for g_i in client_updates:
            g_i_vec = flatten_state(g_i)
            num = torch.dot(g_i_vec, g_server_vec)
            den = (torch.norm(g_i_vec) + 1e-12) * server_norm
            cos_val = (num / den).item()
            cos_trust.append(max(0.0, cos_val))

        cos_trust = np.asarray(cos_trust, dtype=np.float64)
        final = cos_trust * ext_trust
        s = final.sum()
        if s <= 0:
            final = np.ones_like(final, dtype=np.float64)
            s = final.sum()

        coeffs = final / s
        return FederatedAggregator._weighted_sum(weights_list, coeffs)
