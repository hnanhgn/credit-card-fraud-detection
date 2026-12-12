"""Unsupervised feature preparation and cross-fitted target statistics."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

from ..data import CATEGORICAL, CONTINUOUS, FLAGS, FOLDS, SEED, TARGET
from .digits import digit_keys
from .manual import fit_fe_matrices, make_features


def encoded(codes, rows, labels, inner, alpha, log_odds):
    """Only rows from the outer training partition supply labels."""
    size = int(codes.max()) + 1

    def table(mask):
        key = codes[rows[mask]]
        y = labels[mask]
        rate = (np.bincount(key, weights=y, minlength=size) + alpha * y.mean()) / (
            np.bincount(key, minlength=size) + alpha
        )
        if log_odds:
            rate = np.clip(rate, 1e-6, 1 - 1e-6)
            rate = np.log(rate) - np.log1p(-rate)
        return rate.astype("float32")

    result = table(slice(None))[codes]
    for k in np.unique(inner):
        held = inner == k
        result[rows[held]] = table(~held)[codes[rows[held]]]
    return result


class Features:
    def __init__(self, data, cfg):
        self.cfg = cfg
        self.y = data.y
        self.test = np.arange(len(data.train), len(data.train) + len(data.test))
        self.keys = {}
        family = cfg["family"]
        method = cfg["features"]
        x = pd.concat(
            [data.train.drop(columns=[TARGET, "id"]), data.test.drop(columns="id")],
            ignore_index=True,
        )
        if method == "manual":
            allowed = {
                "signals",
                "cvv",
                "amount_risk",
                "merchant_risk",
                "time",
                "velocity",
                "categorical_interactions",
            }
            if set(cfg["groups"]) - allowed:
                raise ValueError("Unknown LightGBM feature group")
            x = make_features(x, cfg["groups"])
        if method == "onehot" and set(cfg["groups"]) - {"auth", "amount", "risk"}:
            raise ValueError("Unknown XGBoost feature group")
        if method == "frequency":
            for c in list(x):
                if x.iloc[: len(self.y)][c].nunique() > 2:
                    x[c + "_freq"] = x[c].map(x[c].value_counts())
        if method == "digits":
            digits = digit_keys(x)
            for name, col in pd.concat([x.astype(str).add_prefix("val_"), digits], axis=1).items():
                self.add_key(name, col, 20)
            for c in CONTINUOUS:
                x["cents_" + c] = digits["cents_" + c].astype("float32")
        if method in ("parts", "exact", "integer", "decimal"):
            for i, c in enumerate(CONTINUOUS):
                parts = data.text[c].str.partition(".")
                for j, kind in enumerate(["integer", "decimal"]):
                    if method in ("parts", "exact", kind):
                        self.add_key(kind + "_" + c, parts[2 * j], 100, 10 * i + j)
            if family == "xgboost":
                # Match the original block order for column subsampling.
                self.keys = dict(
                    sorted(self.keys.items(), key=lambda pair: pair[0].startswith("te_decimal_"))
                )
            if method == "exact":
                for c in x:
                    self.add_key("exact_" + c, x[c], 20)
        self.cats = list(CATEGORICAL)
        if method == "manual":
            self.cats.extend(c for c in x if "__" in c)
        if family == "catboost" or (family == "xgboost" and method != "onehot"):
            self.cats += FLAGS
        if method != "onehot":
            for c in self.cats:
                values = x[c].astype(str)
                if family == "lightgbm":
                    x[c] = pd.Categorical(values, categories=values.unique())
                else:
                    x[c] = values if family == "catboost" else values.astype("category")
            if family == "lightgbm":
                x[FLAGS] = x[FLAGS].astype("int8")
            if self.keys or family == "xgboost":
                cols = x.select_dtypes(include="float64").columns
                x[cols] = x[cols].astype("float32")
        self.base = x

    def add_key(self, name, series, alpha, salt=None):
        codes, _ = pd.factorize(series, use_na_sentinel=False)
        self.keys["te_" + name] = (codes.astype("int32"), alpha, salt)

    def build(self, tr, va, k, include_test=True):
        if self.cfg["features"] == "onehot":
            return self.onehot(tr, va, include_test)
        frame = self.base
        if self.keys:
            family = self.cfg["family"]
            offset = {"lightgbm": 100, "catboost": 0, "xgboost": 1}[family]
            labels = self.y[tr]
            inner = np.empty(len(tr), dtype=int)
            cv = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + k + offset)
            for i, (_, hold) in enumerate(cv.split(tr, labels)):
                inner[hold] = i
            enc = {}
            for name, (codes, alpha, salt) in self.keys.items():
                ids = inner
                if family == "catboost" and salt is not None:
                    ids = np.random.default_rng(1000 * k + salt).permutation(
                        np.arange(len(tr)) % FOLDS
                    )
                enc[name] = encoded(codes, tr, labels, ids, alpha, family != "lightgbm")
            frame = pd.concat([frame, pd.DataFrame(enc)], axis=1)
        return frame.iloc[tr], frame.iloc[va], frame.iloc[self.test] if include_test else None

    def onehot(self, tr, va, include_test):
        fit = self.base.iloc[tr]
        other = self.base.iloc[np.r_[va, self.test] if include_test else va]
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        encoder.fit(fit[CATEGORICAL])

        def transform(df):
            return np.column_stack(
                [
                    df.drop(columns=CATEGORICAL).to_numpy(dtype=np.float32),
                    encoder.transform(df[CATEGORICAL]),
                ]
            )

        a, b = fit_fe_matrices(
            fit, other, transform(fit), transform(other), self.cfg.get("groups", [])
        )
        return a, b[: len(va)], b[len(va) :] if include_test else None
