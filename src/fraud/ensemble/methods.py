"""Blend weights. The optimizer gives half credit for tied scores."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def auc(y, score):
    n = int(y.sum())
    return (rankdata(score)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def weights(method, x, y, cfg):
    m = x.shape[1]
    if method == "equal":
        return np.full(m, 1 / m)
    if method == "hill":
        candidates = np.eye(m)
        scores = [auc(y, v) for v in x.T]
        counts = candidates[np.argmax(scores)].copy()
        best = max(scores)
        for _ in range(cfg["hill_steps"]):
            scores = [auc(y, x @ ((counts + step) / (counts.sum() + 1))) for step in candidates]
            if max(scores) <= best + 1e-7:
                break
            best = max(scores)
            counts[np.argmax(scores)] += 1
        return counts / counts.sum()
    if method == "nm":
        result = minimize(
            lambda t: -auc(y, x @ softmax(t)),
            np.zeros(m),
            method="Nelder-Mead",
            options={"maxiter": cfg["nm_maxiter"], "xatol": 1e-3, "fatol": 1e-7},
        )
        return softmax(result.x)
    if method == "lr":
        sd = x.std(axis=0)
        sd[sd == 0] = 1
        lr = LogisticRegression(C=1, max_iter=1000).fit((x - x.mean(axis=0)) / sd, y)
        w = lr.coef_[0] / sd
        return w / np.abs(w).sum() if w.any() else np.full(m, 1 / m)
    raise ValueError(method)


def choose(scores, tolerance):
    best = max(scores, key=scores.get)
    equal = max(["equal_logit", "equal_rank"], key=scores.get)
    return equal if scores[best] - scores[equal] < tolerance else best


def evaluate(x, y, folds, method, cfg):
    scores = np.empty(len(y))
    aucs = []
    for k in np.unique(folds):
        held = folds == k
        w = weights(method, x[~held], y[~held], cfg)
        scores[held] = x[held] @ w
        aucs.append(roc_auc_score(y[held], scores[held]))
    return scores, np.array(aucs)
