"""Optional Optuna search. Fixed JSON presets reproduce the historical parameter choices."""

import numpy as np
import optuna
from sklearn.metrics import roc_auc_score

from .data import SEED
from .models import fit
from .validation import splits


def tune(cfg, design, device, trials, path):
    family = cfg["family"]
    y = design.y
    mode = "holdout" if family == "catboost" else cfg["validation"]
    count = 2 if family == "xgboost" else 3
    folds = splits(y, mode)[:count]
    cache = [design.build(tr, va, k, include_test=False) for k, (tr, va) in enumerate(folds)]

    def objective(trial):
        if family == "xgboost":
            params = {
                "min_child_weight": trial.suggest_categorical("min_child_weight", [1, 3, 5, 10]),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.3, 10, log=True),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1),
            }
        elif family == "lightgbm":
            shape = trial.suggest_categorical(
                "tree_shape", ["1:2", "2:3", "2:4", "3:4", "3:6", "4:8"]
            )
            depth, leaves = map(int, shape.split(":"))
            params = {
                "max_depth": depth,
                "num_leaves": leaves,
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.1, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 50, 500, log=True),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.35, 0.9),
                "min_split_gain": trial.suggest_float("min_split_gain", 0, 0.25),
            }
        else:
            params = {
                "depth": trial.suggest_int("depth", 2, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 30, log=True),
                "random_strength": trial.suggest_float("random_strength", 0, 10),
                "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 1),
                "max_ctr_complexity": trial.suggest_int("max_ctr_complexity", 1, 2),
            }
        candidate = {**cfg, "params": {**cfg["params"], **params}}
        trial.set_user_attr("configuration", candidate)
        scores = []
        for k, (tr, va) in enumerate(folds):
            pred, _, _ = fit(candidate, cache[k], y, tr, va, k, design.cats, device)
            scores.append(roc_auc_score(y[va], pred))
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=4)
    )
    study.optimize(objective, n_trials=trials)
    study.trials_dataframe().to_csv(path / "trials.csv", index=False)
    return study.best_trial.user_attrs["configuration"]
