"""Resolve local and Kaggle inputs, preserving literal decimal digits for TE."""

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COMPETITION = "playground-series-s6e11"
TARGET = "is_fraud"
CATEGORICAL = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLAGS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
CONTINUOUS = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]
NUMERIC = CONTINUOUS + [
    "txn_count_last_24h",
    "card_age_months",
    "customer_age",
    "cvv_retry_count",
    "time_of_day_hour",
    "day_of_week",
    "prior_disputes",
]
FEATURES = NUMERIC + CATEGORICAL + FLAGS
SEED = 42
FOLDS = 5


@dataclass
class Dataset:
    train: pd.DataFrame
    test: pd.DataFrame
    sample: pd.DataFrame
    text: pd.DataFrame
    quick: bool

    @property
    def y(self):
        return self.train[TARGET].to_numpy(dtype="int8")


def data_dir(directory=None):
    custom = directory or os.getenv("FRAUD_DATA")
    kaggle = Path("/kaggle/input")
    roots = (
        [Path(custom)]
        if custom
        else [
            ROOT / COMPETITION,
            ROOT / "data",
            kaggle / "competitions" / COMPETITION,
            kaggle / COMPETITION,
        ]
    )
    for root in roots:
        if all(
            (root / name).is_file() for name in ["train.csv", "test.csv", "sample_submission.csv"]
        ):
            return root
    raise FileNotFoundError(f"Missing competition CSVs in {roots}. Set FRAUD_DATA.")


def load(directory=None, quick=False):
    root = data_dir(directory)
    frames = []
    literal = []
    for name, limit in [("train", 5000), ("test", 1000)]:
        frame = pd.read_csv(
            root / f"{name}.csv", nrows=limit if quick else None, dtype={c: str for c in CONTINUOUS}
        )
        expected = {"id", *FEATURES} | ({TARGET} if name == "train" else set())
        if set(frame) != expected or frame.isna().any().any() or not frame.id.is_unique:
            raise ValueError(f"Invalid columns, missing values or duplicate IDs in {name}")
        literal.append(frame[CONTINUOUS].copy())
        frame[CONTINUOUS] = frame[CONTINUOUS].apply(pd.to_numeric)
        frames.append(frame)
    train, test = frames
    if set(train[TARGET]) != {0, 1} or train.id.isin(test.id).any():
        raise ValueError("Invalid target or overlapping IDs")
    sample = pd.read_csv(root / "sample_submission.csv")
    if quick:
        sample = sample[sample.id.isin(test.id)].reset_index(drop=True)
    if list(sample) != ["id", TARGET] or not sample.id.is_unique or set(sample.id) != set(test.id):
        raise ValueError("Submission template does not match test")
    return Dataset(train, test, sample, pd.concat(literal, ignore_index=True), quick)
