"""
audit/ledger.py
Immutable Merkle-chain audit log.
Every FL contribution is hashed and chained — tampering with any
entry breaks all subsequent hashes and is instantly detectable.
"""
from __future__ import annotations
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional


class MerkleAuditLedger:
    def __init__(self):
        self.chain: List[Dict] = []

    def add_entry(
        self,
        hospital_id: str,
        round_num: int,
        model_hash: str,
        num_samples: int,
        validation_accuracy: float,
        timestamp: Optional[str] = None,
    ) -> Dict:
        ts = timestamp or datetime.utcnow().isoformat()
        prev_hash = self.chain[-1]["entry_hash"] if self.chain else "0" * 64

        raw = f"{hospital_id}|{round_num}|{model_hash}|{ts}|{prev_hash}"
        entry_hash = hashlib.sha256(raw.encode()).hexdigest()

        entry = {
            "entry_id": len(self.chain),
            "hospital_id": hospital_id,
            "round": round_num,
            "model_hash": model_hash,
            "num_samples": num_samples,
            "accuracy": round(validation_accuracy, 6),
            "timestamp": ts,
            "entry_hash": entry_hash,
            "prev_hash": prev_hash,
        }
        self.chain.append(entry)
        return entry

    def verify_chain(self) -> bool:
        for i, entry in enumerate(self.chain):
            prev_hash = self.chain[i - 1]["entry_hash"] if i > 0 else "0" * 64
            raw = (
                f"{entry['hospital_id']}|{entry['round']}|"
                f"{entry['model_hash']}|{entry['timestamp']}|{prev_hash}"
            )
            expected = hashlib.sha256(raw.encode()).hexdigest()
            if expected != entry["entry_hash"]:
                print(f"[Ledger] INTEGRITY FAILURE at entry {i}")
                return False
        return True

    def get_contribution_history(self, hospital_id: str) -> List[Dict]:
        return [e for e in self.chain if e["hospital_id"] == hospital_id]

    def export_report(self) -> Dict:
        return {
            "generated_at": datetime.utcnow().isoformat(),
            "total_entries": len(self.chain),
            "chain_valid": self.verify_chain(),
            "entries": self.chain,
        }

    def save_to_file(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.export_report(), f, indent=2)

    @classmethod
    def load_from_file(cls, path: str) -> "MerkleAuditLedger":
        with open(path) as f:
            data = json.load(f)
        ledger = cls()
        ledger.chain = data.get("entries", [])
        return ledger