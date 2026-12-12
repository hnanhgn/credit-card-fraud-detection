"""Tables shared by the EDA notebook and reports."""

import pandas as pd
from scipy.stats import ks_2samp

from .data import FEATURES, NUMERIC, SEED, TARGET


def drift(data):
    rows = []
    for column in FEATURES:
        a, b = data.train[column], data.test[column]
        if column in NUMERIC:

            def sample(v):
                return v.sample(n=min(len(v), 100000), random_state=SEED)

            method = "KS"
            delta = ks_2samp(sample(a), sample(b)).statistic
        else:
            method = "TVD"
            delta = (
                a.value_counts(normalize=True)
                .sub(b.value_counts(normalize=True), fill_value=0)
                .abs()
                .sum()
                / 2
            )
        rows.append({"feature": column, "method": method, "distance": delta})
    return pd.DataFrame(rows).sort_values("distance", ascending=False)


def fraud_rate(train, feature):
    key = train[feature]
    if feature in NUMERIC and key.nunique() > 20:
        key = pd.qcut(key, 10, duplicates="drop")
    table = train.groupby(key, observed=True)[TARGET].agg(count="size", fraud_rate="mean")
    table["lift"] = table.fraud_rate / train[TARGET].mean()
    return table
