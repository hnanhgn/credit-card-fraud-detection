"""Model-specific fitting. Predictions remain on each notebook's native scale."""

from inspect import signature

from ..data import SEED


def fit(cfg, frames, y, tr, va, k, cats, device, refit=False):
    train, valid, test = frames
    params = dict(cfg["params"])
    rounds = cfg["rounds"]
    family = cfg["family"]
    if family == "catboost":
        from catboost import CatBoostClassifier

        model = CatBoostClassifier(
            **params,
            iterations=rounds,
            random_seed=SEED,
            task_type=device.upper(),
            verbose=False,
            allow_writing_files=False,
            use_best_model=False,
            thread_count=4,
        )
        model.fit(train, y[tr], cat_features=cats)

        def predict(x):
            return model.predict_proba(x)[:, 1]
    elif family == "lightgbm":
        import lightgbm as lgb

        if device != "cpu":
            raise ValueError("LightGBM presets use CPU")
        model = lgb.LGBMClassifier(
            **params,
            objective="binary",
            metric="auc",
            n_estimators=rounds,
            random_state=SEED,
            n_jobs=4,
            verbosity=-1,
        )
        options = {}
        if not refit:
            if "eval_X" in signature(model.fit).parameters:
                options.update(eval_X=valid, eval_y=y[va])
            else:
                options["eval_set"] = [(valid, y[va])]
            options["callbacks"] = [lgb.early_stopping(200, first_metric_only=True, verbose=False)]
        model.fit(train, y[tr], categorical_feature=cats, **options)
        rounds = model.best_iteration_ or rounds

        def predict(x):
            return model.predict_proba(x, num_iteration=rounds)[:, 1]
    elif family == "xgboost":
        import xgboost as xgb

        margin = cfg["features"] != "onehot"
        model = xgb.XGBClassifier(
            **params,
            n_estimators=rounds,
            objective="binary:logistic",
            tree_method="hist",
            device="cuda" if device == "gpu" else "cpu",
            enable_categorical=margin,
            eval_metric="auc",
            n_jobs=4,
            random_state=SEED + k + 1 if margin else SEED,
            early_stopping_rounds=None if refit or margin else 50,
        )
        options = {} if refit or margin else {"eval_set": [(valid, y[va])]}
        model.fit(train, y[tr], verbose=False, **options)
        if options:
            rounds = model.best_iteration + 1

        def predict(x):
            return model.predict(x, output_margin=True) if margin else model.predict_proba(x)[:, 1]
    else:
        raise ValueError(family)
    return None if refit else predict(valid), None if test is None else predict(test), rounds
