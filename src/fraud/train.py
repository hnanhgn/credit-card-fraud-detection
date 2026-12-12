"""Run one experiment without depending on notebook state."""

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata

from .data import SEED, load
from .features import Features
from .models import fit
from .outputs import config, environment, new_run, submission, write_json
from .validation import metrics, splits


def train(name, *, quick=False, device="cpu", data=None, trials=0, groups=None):
    cfg = config(name)
    if groups is not None:
        if cfg["features"] not in ("manual", "onehot"):
            raise ValueError("Only holdout experiments accept feature groups")
        cfg["groups"] = groups
    if device not in ("cpu", "gpu"):
        raise ValueError(device)
    if data is None:
        data = load(quick=quick)
    if data.quick != quick:
        raise ValueError("Data and run mode must match")
    if quick:
        cfg["rounds"] = 12
    family = cfg["family"]
    mode = cfg["validation"]
    margin = family == "xgboost" and cfg["features"] != "onehot"
    design = Features(data, cfg)
    y = data.y
    path = new_run(name, quick)
    path.mkdir(parents=True)
    if trials:
        from .tune import tune

        cfg = tune(cfg, design, device, trials, path)
    oof = np.full(len(y), np.nan)
    ids = np.full(len(y), -1)
    predictions = []
    scores = []
    for k, (tr, va) in enumerate(splits(y, mode)):
        frames = design.build(tr, va, k, include_test=mode == "cv")
        valid, test, rounds = fit(cfg, frames, y, tr, va, k, design.cats, device)
        del frames
        ids[va] = k
        oof[va] = valid
        scores.append({"fold": k, "rounds": int(rounds), **metrics(y[va], valid)})
        print(f"{name} fold {k + 1} AUC {scores[-1]['auc']:.6f}", flush=True)
        if mode == "cv":
            predictions.append(test)
    if mode == "holdout":
        all_rows = np.arange(len(y))
        frames = design.build(all_rows, all_rows[:0], 0)
        _, test, _ = fit(
            {**cfg, "rounds": rounds},
            frames,
            y,
            all_rows,
            all_rows[:0],
            0,
            design.cats,
            device,
            refit=True,
        )
        predictions.append(test)
    mask = ids >= 0
    if mode == "cv" and not mask.all():
        raise ValueError("Incomplete OOF")
    summary = {
        "experiment": name,
        "validation": mode,
        **metrics(y[mask], oof[mask]),
        "mean_fold_auc": float(np.mean([s["auc"] for s in scores])),
    }
    pred = np.mean(predictions, axis=0)
    results = pd.DataFrame({"id": data.test.id, "pred": pred})
    if family == "lightgbm" and mode == "cv":
        results["rank_pred"] = np.mean([rankdata(v) / len(v) for v in predictions], axis=0)
        submission(data.sample, data.test.id, results.rank_pred).to_csv(
            path / "submission_rank.csv", index=False
        )
    results.to_csv(path / "test.csv", index=False)
    pd.DataFrame(
        {
            "id": data.train.id.to_numpy()[mask],
            "fold": ids[mask],
            "is_fraud": y[mask],
            "pred": oof[mask],
        }
    ).to_csv(path / ("oof.csv" if mode == "cv" else "validation.csv"), index=False)
    submission(data.sample, data.test.id, expit(pred) if margin else pred).to_csv(
        path / "submission.csv", index=False
    )
    pd.DataFrame(scores).to_csv(path / "folds.csv", index=False)
    write_json(
        path / "config.json",
        dict(
            cfg,
            experiment=name,
            device=device,
            seed=SEED,
            quick=quick,
            scale="logit" if margin else "prob",
            environment=environment(family),
            trials=trials,
        ),
    )
    write_json(path / "metrics.json", summary)
    return path
