import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from urllib.error import URLError, HTTPError

def _read_csv_with_fallback(urls: list[str], **kwargs) -> pd.DataFrame:
    last_err: Exception | None = None
    for url in urls:
        try:
            return pd.read_csv(url, **kwargs)
        except (HTTPError, URLError, OSError, ValueError) as e:
            last_err = e
            continue
    raise RuntimeError(f"Failed to download dataset from all sources: {urls}") from last_err


def load_pima() -> pd.DataFrame:
    cols = [
        "pregnancies",
        "glucose",
        "blood_pressure",
        "skin_thickness",
        "insulin",
        "bmi",
        "diabetes_pedigree",
        "age",
        "target",
    ]
    urls = [
        # Stable mirror
        "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
        # Legacy UCI path
        "https://archive.ics.uci.edu/ml/machine-learning-databases/pima-indians-diabetes/pima-indians-diabetes.data",
    ]
    return _read_csv_with_fallback(urls, header=None, names=cols)


def load_cleveland() -> pd.DataFrame:
    cols = [
        "age",
        "sex",
        "cp",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal",
        "target_raw",
    ]
    urls = [
        "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
        # Mirrors
        "https://raw.githubusercontent.com/ismailuddin/heart-disease-prediction/master/data/processed.cleveland.data",
        "https://raw.githubusercontent.com/sravanthi-cs/Heart-Disease-Prediction/master/processed.cleveland.data",
    ]
    df = _read_csv_with_fallback(urls, header=None, names=cols, na_values="?")
    df = df.dropna().reset_index(drop=True)
    df["target"] = (df["target_raw"].astype(float) > 0).astype(int)
    df = df.drop(columns=["target_raw"])
    return df


def dirichlet_partition(df: pd.DataFrame, n_hospitals: int, alpha: float, seed: int) -> list[pd.DataFrame]:
    rng = np.random.default_rng(seed)
    y = df["target"].to_numpy()
    idx_by_hospital: list[list[int]] = [[] for _ in range(n_hospitals)]

    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        proportions = rng.dirichlet([alpha] * n_hospitals)
        cuts = (np.cumsum(proportions) * len(cls_idx)).astype(int)[:-1]
        splits = np.split(cls_idx, cuts)
        for h in range(n_hospitals):
            idx_by_hospital[h].extend(splits[h].tolist())

    partitions = []
    for h in range(n_hospitals):
        part = df.iloc[idx_by_hospital[h]].sample(frac=1.0, random_state=seed).reset_index(drop=True)
        partitions.append(part)
    return partitions


def auc_baseline(df: pd.DataFrame, seed: int) -> float:
    if len(df) < 20 or df["target"].nunique() < 2:
        return float("nan")

    X = df.drop(columns=["target"]).to_numpy(dtype=np.float64)
    y = df["target"].to_numpy(dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )

    clf = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000)),
        ]
    )
    clf.fit(X_train, y_train)
    prob = clf.predict_proba(X_test)[:, 1]
    return float(roc_auc_score(y_test, prob))


def save_partitions(
    dataset_name: str, partitions: list[pd.DataFrame], root: Path
) -> None:
    for i, part in enumerate(partitions, start=1):
        out_dir = root / f"hospital_{i}"
        out_dir.mkdir(parents=True, exist_ok=True)
        part.to_csv(out_dir / f"{dataset_name}.csv", index=False)


def print_summary(dataset_name: str, partitions: list[pd.DataFrame]) -> None:
    rows = []
    for i, part in enumerate(partitions, start=1):
        means = part.drop(columns=["target"]).mean().round(3).to_dict()
        rows.append(
            {
                "dataset": dataset_name,
                "hospital": f"hospital_{i}",
                "num_samples": int(len(part)),
                "positive_rate": float(part["target"].mean()) if len(part) else float("nan"),
                "feature_means": means,
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate non-IID hospital datasets for FL.")
    parser.add_argument("--num-hospitals", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.num_hospitals < 2:
        raise ValueError("--num-hospitals must be >= 2")
    if args.alpha <= 0:
        raise ValueError("--alpha must be > 0")

    datasets_root = Path("./experiments/datasets")
    results_root = Path("./experiments/results")
    datasets_root.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)

    pima = load_pima()
    heart = load_cleveland()

    pima_parts = dirichlet_partition(pima, args.num_hospitals, args.alpha, args.seed)
    heart_parts = dirichlet_partition(heart, args.num_hospitals, args.alpha, args.seed + 1)

    save_partitions("pima_diabetes", pima_parts, datasets_root)
    save_partitions("cleveland_heart", heart_parts, datasets_root)

    print_summary("pima_diabetes", pima_parts)
    print_summary("cleveland_heart", heart_parts)

    baselines: dict[str, dict] = {
        "config": {
            "num_hospitals": args.num_hospitals,
            "alpha": args.alpha,
            "seed": args.seed,
        },
        "datasets": {},
    }

    for name, full_df, parts in [
        ("pima_diabetes", pima, pima_parts),
        ("cleveland_heart", heart, heart_parts),
    ]:
        siloed = {f"hospital_{i+1}": auc_baseline(parts[i], args.seed) for i in range(len(parts))}
        centralised = auc_baseline(full_df, args.seed)
        baselines["datasets"][name] = {
            "siloed_auc": siloed,
            "centralised_upper_bound_auc": centralised,
        }

    out_file = results_root / "baselines.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(baselines, f, indent=2)

    print(f"\nSaved baselines to: {out_file}")


if __name__ == "__main__":
    main()