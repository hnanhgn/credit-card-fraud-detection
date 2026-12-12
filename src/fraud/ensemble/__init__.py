"""Combine explicit run directories, keeping the three base models separate."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from ..data import load
from ..outputs import aligned, config, new_run, submission, write_json
from ..validation import fold_ids, metrics
from .methods import choose, evaluate, weights

LEGACY = {
    "xgb_opt": ("xgb_opt_oof.csv", "xgb_opt_test.csv", "pred", "pred", "logit"),
    "cat_te": ("oof_catboost_te.csv", "submission.csv", "oof", "is_fraud", "prob"),
    "lgb_v2": ("lgb_oof_v2.csv", "lgb_test_v2.csv", "lgb_pred", "lgb_pred", "prob"),
    "lgb_te": ("lgb_oof.csv", "lgb_test.csv", "lgb_pred", "lgb_pred", "prob"),
}


def read_pair(folder, name, data, folds):
    folder = Path(folder)
    if (folder / "config.json").exists():
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if cfg["experiment"] != name or cfg["validation"] != "cv" or cfg["quick"] != data.quick:
            raise ValueError(f"Unexpected run for {name}")
        op, tp, oc, tc, scale = "oof.csv", "test.csv", "pred", "pred", cfg["scale"]
    else:
        op, tp, oc, tc, scale = LEGACY[name]
    oof = pd.read_csv(folder / op)
    test = pd.read_csv(folder / tp)
    if "fold" in oof:
        actual = aligned(oof, data.train.id, "fold")
        if not np.array_equal(actual - actual.min(), folds):
            raise ValueError(f"Fold mismatch for {name}")
    if "is_fraud" in oof and not np.array_equal(aligned(oof, data.train.id, "is_fraud"), data.y):
        raise ValueError(f"Label mismatch for {name}")

    def convert(v):
        if scale == "logit":
            return v
        if scale != "prob" or np.any((v < 0) | (v > 1)):
            raise ValueError(f"Invalid prediction scale for {name}")
        return logit(np.clip(v, 1e-7, 1 - 1e-7))

    return convert(aligned(oof, data.train.id, oc)), convert(aligned(test, data.test.id, tc))


def blend(runs, *, name="three_models", quick=False, data=None):
    cfg = config(name)
    models = cfg["models"]
    if set(models) != set(runs):
        raise ValueError(f"Expected inputs {models}")
    if data is None:
        data = load(quick=quick)
    if data.quick != quick:
        raise ValueError("Data and run mode must match")
    y = data.y
    folds = fold_ids(y)
    pairs = [read_pair(runs[n], n, data, folds) for n in models]
    z, t = [np.column_stack(cols) for cols in zip(*pairs)]
    path = new_run(name, quick)
    path.mkdir(parents=True)
    results = []
    saved = {}
    if name == "lightgbm":
        key = "lightgbm_20_80"
        w = np.array(cfg["weights"])
        score = expit(z) @ w
        pred = expit(t) @ w
        saved[key] = dict(zip(models, w.tolist()))
        aucs = [roc_auc_score(y[folds == k], score[folds == k]) for k in np.unique(folds)]
        results.append({"method": key, "mean_fold_auc": float(np.mean(aucs)), **metrics(y, score)})
    else:
        spaces = {
            "logit": (z, t),
            "rank": (rankdata(z, axis=0) / len(z), rankdata(t, axis=0) / len(t)),
        }
        pd.DataFrame(spaces["rank"][0], columns=models).corr().to_csv(path / "correlation.csv")
        single = np.array(
            [[roc_auc_score(y[folds == k], v[folds == k]) for k in np.unique(folds)] for v in z.T]
        )
        reference = single[np.argmax(single.mean(axis=1))]
        scores = {}
        means = {}
        for space, (x, _) in spaces.items():
            for method in ["equal", "hill", "nm", "lr"]:
                label = f"{method}_{space}"
                s, aucs = evaluate(x, y, folds, method, cfg)
                scores[label] = s
                means[label] = float(aucs.mean())
                results.append(
                    {
                        "method": label,
                        "mean_fold_auc": means[label],
                        "delta": float((aucs - reference).mean()),
                        "folds_better": int(sum(aucs > reference)),
                        **metrics(y, s),
                    }
                )
        key = choose(means, cfg["tie_tol"])
        score = scores[key]
        for label in dict.fromkeys([key, "equal_rank", "hill_logit", "nm_logit"]):
            method, space = label.split("_")
            x, xt = spaces[space]
            w = weights(method, x, y, cfg)
            saved[label] = dict(zip(models, w.tolist()))
            raw = xt @ w
            p = expit(raw) if space == "logit" and method != "lr" else rankdata(raw) / len(raw)
            submission(data.sample, data.test.id, p).to_csv(
                path / f"submission_ens_{label}.csv", index=False
            )
            if label == key:
                pred = p
    table = pd.DataFrame(results).sort_values("mean_fold_auc", ascending=False)
    table.to_csv(path / "comparison.csv", index=False)
    summary = next(row for row in results if row["method"] == key)
    write_json(path / "weights.json", saved)
    write_json(
        path / "config.json", dict(cfg, quick=quick, inputs={n: Path(runs[n]).name for n in models})
    )
    pd.DataFrame({"id": data.train.id, "fold": folds, "is_fraud": y, "score": score}).to_csv(
        path / "oof.csv", index=False
    )
    submission(data.sample, data.test.id, pred).to_csv(path / "submission.csv", index=False)
    write_json(path / "metrics.json", dict(summary, experiment=name, validation="blend"))
    return path
