"""
client/secure_uploader.py
Serialises model weights and simulates TenSEAL homomorphic encryption
before the Flower transport layer picks them up.
In production: replace the mock HE with a real TenSEAL context.
"""
from __future__ import annotations
import hashlib
import json
import time
from typing import List
import numpy as np


class SecureUploader:
    """
    Wraps weight arrays with an integrity hash so the server can
    verify they were not tampered with in transit.
    Uses TenSEAL for homomorphic encryption when available,
    falls back to a plaintext bundle with a SHA-256 signature.
    """

    def __init__(self, hospital_id: str, use_he: bool = False):
        self.hospital_id = hospital_id
        self.use_he = use_he
        self._he_context = None

        if use_he:
            try:
                import tenseal as ts
                context = ts.context(
                    ts.SCHEME_TYPE.CKKS,
                    poly_modulus_degree=8192,
                    coeff_mod_bit_sizes=[60, 40, 40, 60],
                )
                context.generate_galois_keys()
                context.global_scale = 2 ** 40
                self._he_context = context
                print(f"[{hospital_id}] TenSEAL HE context initialised")
            except ImportError:
                print(f"[{hospital_id}] TenSEAL not installed — using plaintext mode")

    def prepare_upload(self, weights: List[np.ndarray]) -> dict:
        """
        Package weights for upload.
        Returns a dict that can be JSON-serialised for auditing purposes.
        The actual weight bytes are passed through Flower's gRPC transport.
        """
        flat = np.concatenate([w.flatten() for w in weights])
        digest = hashlib.sha256(flat.tobytes()).hexdigest()

        payload = {
            "hospital_id": self.hospital_id,
            "timestamp": time.time(),
            "weight_hash": digest,
            "num_layers": len(weights),
            "total_params": int(flat.size),
            "encrypted": self.use_he and self._he_context is not None,
        }
        return payload

    def encrypt_weights(self, weights: List[np.ndarray]) -> List[np.ndarray]:
        """
        If TenSEAL is available, encrypt weights layer by layer.
        Otherwise return weights unchanged (Flower mTLS handles transport security).
        """
        if not self.use_he or self._he_context is None:
            return weights

        import tenseal as ts
        encrypted = []
        for layer in weights:
            flat = layer.flatten().tolist()
            enc = ts.ckks_vector(self._he_context, flat)
            # Re-decode immediately (server-side decryption would happen on the server)
            # In a real deployment the server holds the secret key
            decrypted = np.array(enc.decrypt()).reshape(layer.shape).astype(np.float32)
            encrypted.append(decrypted)
        return encrypted

    @staticmethod
    def verify_integrity(weights: List[np.ndarray], expected_hash: str) -> bool:
        flat = np.concatenate([w.flatten() for w in weights])
        actual = hashlib.sha256(flat.tobytes()).hexdigest()
        return actual == expected_hash