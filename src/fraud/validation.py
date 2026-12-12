import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from .data import FOLDS, SEED


def splits(y, mode="cv"):
    idx = np.arange(len(y))
    if mode == "holdout":
        return [train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y)]
    if mode != "cv":
        raise ValueError(mode)
    return list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(idx, y))


def fold_ids(y):
    ids = np.full(len(y), -1, dtype=int)
    for k, (_, va) in enumerate(splits(y)):
        ids[va] = k
    return ids


def metrics(y, p):
    return {"auc": float(roc_auc_score(y, p)), "ap": float(average_precision_score(y, p))}
