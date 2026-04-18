"""
client/fhir_adapter.py
Converts FHIR R4 Bundle JSON into a pandas DataFrame for model training.
"""
from __future__ import annotations
import json
from datetime import date
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

LOINC_MAP = {
    "4548-4":  "hba1c",
    "39156-5": "bmi",
    "8480-6":  "systolic_bp",
    "8462-4":  "diastolic_bp",
    "1558-6":  "fasting_glucose",
    "2093-3":  "cholesterol",
}

ICD_FLAGS = {
    "E11": "has_diabetes",
    "I10": "has_hypertension",
    "I25": "has_heart_disease",
}

MED_FLAGS = {
    "insulin":   "on_insulin",
    "metformin": "on_metformin",
    "statin":    "on_statin",
}


class FHIRAdapter:
    def __init__(self):
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()

    def load_bundle(self, filepath: str) -> dict:
        with open(filepath) as f:
            return json.load(f)

    def extract_patient_features(self, bundle: dict) -> pd.DataFrame:
        entries = bundle.get("entry", [])
        rows = []

        patients: dict = {}
        observations: dict = {}
        conditions: dict = {}
        medications: dict = {}

        for entry in entries:
            res = entry.get("resource", {})
            rt = res.get("resourceType", "")

            if rt == "Patient":
                pid = res.get("id", "unknown")
                bd = res.get("birthDate", "1970-01-01")
                try:
                    age = (date.today() - date.fromisoformat(bd)).days // 365
                except Exception:
                    age = np.nan
                gender = 1 if res.get("gender", "").lower() == "male" else 0
                patients[pid] = {"age": age, "gender": gender}

            elif rt == "Observation":
                pid = self._ref_id(res.get("subject", {}).get("reference", ""))
                code = self._loinc_code(res)
                value = self._observation_value(res)
                if code and value is not None:
                    observations.setdefault(pid, {})[code] = value

            elif rt == "Condition":
                pid = self._ref_id(res.get("subject", {}).get("reference", ""))
                icd = self._icd_code(res)
                if icd:
                    conditions.setdefault(pid, set()).add(icd)

            elif rt == "MedicationRequest":
                pid = self._ref_id(res.get("subject", {}).get("reference", ""))
                med = self._med_name(res)
                if med:
                    medications.setdefault(pid, set()).add(med)

        for pid, pdata in patients.items():
            row = {**pdata}
            obs = observations.get(pid, {})
            for loinc, feat in LOINC_MAP.items():
                row[feat] = obs.get(feat, np.nan)
            cond = conditions.get(pid, set())
            for icd, flag in ICD_FLAGS.items():
                row[flag] = int(any(icd in c for c in cond))
            meds = medications.get(pid, set())
            for keyword, flag in MED_FLAGS.items():
                row[flag] = int(any(keyword in m.lower() for m in meds))
            rows.append(row)

        return pd.DataFrame(rows)

    def normalise_features(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = df.columns.tolist()
        arr = self.imputer.fit_transform(df[cols])
        arr = self.scaler.fit_transform(arr)
        return pd.DataFrame(arr, columns=cols)

    def get_label(self, bundle: dict, disease: str = "diabetes") -> pd.Series:
        entries = bundle.get("entry", [])
        labels = {}
        target_icd = "E11" if disease == "diabetes" else "I25"
        for entry in entries:
            res = entry.get("resource", {})
            if res.get("resourceType") == "Condition":
                pid = self._ref_id(res.get("subject", {}).get("reference", ""))
                icd = self._icd_code(res)
                if icd and target_icd in icd:
                    labels[pid] = 1
                else:
                    labels.setdefault(pid, 0)
        return pd.Series(labels, name="label")

    def bundle_to_dataframe(self, filepath: str, disease: str = "diabetes") -> pd.DataFrame:
        bundle = self.load_bundle(filepath)
        features = self.extract_patient_features(bundle)
        labels = self.get_label(bundle, disease)
        df = features.copy()
        df["label"] = labels.reindex(df.index).fillna(0).astype(int)
        return df

    # ── helpers ───────────────────────────────────────────────────────────────
    @staticmethod
    def _ref_id(ref: str) -> str:
        return ref.split("/")[-1] if "/" in ref else ref

    @staticmethod
    def _loinc_code(res: dict) -> Optional[str]:
        for coding in res.get("code", {}).get("coding", []):
            code = coding.get("code", "")
            if code in LOINC_MAP:
                return LOINC_MAP[code]
        return None

    @staticmethod
    def _observation_value(res: dict) -> Optional[float]:
        vq = res.get("valueQuantity", {})
        if vq:
            return vq.get("value")
        return None

    @staticmethod
    def _icd_code(res: dict) -> Optional[str]:
        for coding in res.get("code", {}).get("coding", []):
            if "icd" in coding.get("system", "").lower():
                return coding.get("code", "")
        return None

    @staticmethod
    def _med_name(res: dict) -> Optional[str]:
        med_code = res.get("medicationCodeableConcept", {})
        for coding in med_code.get("coding", []):
            return coding.get("display", "").lower()
        return None