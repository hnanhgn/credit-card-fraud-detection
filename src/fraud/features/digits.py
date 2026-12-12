import numpy as np
import pandas as pd

from ..data import CONTINUOUS


def digit_keys(df):
    keys = {}
    for c in CONTINUOUS:
        x = np.abs(df[c].to_numpy(dtype=np.float64))
        missing = ~np.isfinite(x)
        x = np.where(missing, 0, x)
        i = np.floor(x + 1e-09).astype(np.int64)
        s = pd.Series(i).astype(str)
        vals = {
            "cents": np.round(x * 100).astype(np.int64) % 100,
            "int": i,
            "ten": i // 10,
            "dec": np.floor(x * 10 + 1e-06).astype(np.int64),
            "lead1": (s.str.len() * 10 + s.str[0].astype(int)).to_numpy(),
            "lead2": (s.str.len() * 100 + s.str[:2].astype(int)).to_numpy(),
        }
        for name, values in vals.items():
            keys[f"{name}_{c}"] = np.where(missing, -1, values)
    return pd.DataFrame(keys)
