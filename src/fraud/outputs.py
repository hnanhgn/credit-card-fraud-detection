import json
import os
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT, TARGET


def config(name):
    folder = Path(os.getenv("FRAUD_CONFIGS", ROOT / "configs"))
    paths = [p for p in folder.glob("*/*.json") if p.stem == name]
    if len(paths) != 1:
        raise ValueError(f"Unknown or ambiguous experiment {name} in {folder}")
    return json.loads(paths[0].read_text(encoding="utf-8"))


def output_root():
    default = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else ROOT
    return Path(os.getenv("FRAUD_OUTPUT", default / "outputs"))


def new_run(name, quick):
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return output_root() / ("quick" if quick else "full") / f"{name}-{stamp}"


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def environment(family):
    return {
        "python": platform.python_version(),
        **{n: version(n) for n in ["numpy", "pandas", "scikit-learn", "scipy", family]},
    }


def aligned(df, ids, column):
    if not df.id.is_unique or len(df) != len(ids) or not pd.Index(ids).is_unique:
        raise ValueError("Duplicate IDs or inconsistent row counts")
    pred = df.set_index("id")[column].reindex(ids).to_numpy(dtype=float)
    if not np.isfinite(pred).all():
        raise ValueError("Missing IDs or non-finite scores")
    return pred


def submission(sample, ids, p):
    scores = aligned(pd.DataFrame({"id": ids, "pred": p}), sample.id, "pred")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("Scores outside [0,1]")
    return pd.DataFrame({"id": sample.id, TARGET: scores})


def history(quick):
    directory = output_root() / ("quick" if quick else "full")
    return pd.DataFrame(
        [
            dict(run=p.parent.name, **json.loads(p.read_text(encoding="utf-8")))
            for p in sorted(directory.glob("*/metrics.json"))
        ]
    )
