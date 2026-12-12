import hashlib
import json

import nbformat
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from fraud.data import CATEGORICAL, FLAGS, NUMERIC, ROOT, load
from fraud.ensemble import blend, read_pair
from fraud.ensemble.methods import auc, choose
from fraud.features import Features, encoded
from fraud.outputs import config, submission
from fraud.train import train
from fraud.validation import fold_ids, splits


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    # Tiny synthetic dataset for CI. Never publish the competition data.
    rng = np.random.default_rng(22)
    n = 1200
    frame = pd.DataFrame({"id": np.arange(n)})
    for name in NUMERIC:
        frame[name] = rng.integers(0, 15, n)
    frame["amount_usd"] = rng.choice(["32.08", "32.8", "3.50"], n)
    for name in CATEGORICAL:
        frame[name] = rng.choice(["a", "b", "c"], n)
    for name in FLAGS:
        frame[name] = rng.random(n) < 0.25
    test = frame.iloc[1000:]
    train = frame.iloc[:1000].copy()
    train["is_fraud"] = ((train.velocity_score > 10) & train.used_vpn).astype(int)
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    test[["id"]].iloc[::-1].assign(is_fraud=0).to_csv(
        tmp_path / "sample_submission.csv", index=False
    )
    monkeypatch.setenv("FRAUD_OUTPUT", str(tmp_path / "runs"))
    return load(tmp_path, quick=True)


def test_sources():
    archive = ROOT / "notebooks/archive"
    rows = json.loads((archive / "manifest.json").read_text())
    assert len(rows) == 14
    for row in rows:
        assert hashlib.sha256((archive / row["path"]).read_bytes()).hexdigest() == row["sha256"]
    books = list((ROOT / "notebooks").glob("*.ipynb"))
    assert len(books) == 6
    for path in books:
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        for cell in book.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(path), "exec")


def test_submission(dataset):
    ids = dataset.test.id
    scores = np.linspace(0, 1, len(ids))
    result = submission(dataset.sample, ids, scores)
    assert np.allclose(result.is_fraud, scores[::-1])
    for invalid in [np.inf, np.nan, 1.1, -0.1]:
        scores[0] = invalid
        with pytest.raises(ValueError):
            submission(dataset.sample, ids, scores)
    with pytest.raises(ValueError):
        submission(dataset.sample, np.zeros(len(ids)), scores)


def test_target_encoding():
    codes = np.array([0, 0, 0, 1, 2])
    rows = np.arange(4)
    ids = np.array([0, 0, 1, 1])
    y = np.array([0, 1, 1, 1])
    p = encoded(codes, rows, y, ids, 20, False)
    assert p[4] == pytest.approx(y.mean())
    assert p[0] == 1
    y[0] = 1
    assert encoded(codes, rows, y, ids, 20, False)[0] == p[0]


@pytest.mark.parametrize(("name", "cols"), [("xgb_opt", 60), ("lgb_v2", 90), ("cat_te", 60)])
def test_no_outer_leakage(dataset, name, cols):
    tr, va = splits(dataset.y)[0]
    before = Features(dataset, config(name))
    if name != "lgb_v2":
        assert len(set(before.keys["te_decimal_amount_usd"][0])) == 3
    expected = before.build(tr, va, 0)
    dataset.train.loc[va, "is_fraud"] = 1 - dataset.train.loc[va, "is_fraud"]
    after = Features(dataset, config(name)).build(tr, va, 0)
    for a, b in zip(expected, after):
        assert a.shape[1] == cols
        pd.testing.assert_frame_equal(a, b)


def test_auc_and_tolerance():
    y = np.array([0, 0, 1, 1, 0])
    s = np.array([1, 2, 2, 3, 1])
    assert auc(y, s) == pytest.approx(roc_auc_score(y, s))
    scores = {"hill_logit": 0.950805, "equal_rank": 0.950781, "equal_logit": 0.950780}
    assert choose(scores, 0.00003) == "equal_rank"
    assert choose(scores, 0.00001) == "hill_logit"


def test_end_to_end(dataset):
    runs = {
        model: train(model, data=dataset, quick=True) for model in config("three_models")["models"]
    }
    result = blend(runs, data=dataset, quick=True)
    assert len(pd.read_csv(result / "comparison.csv")) == 8
    assert pd.read_csv(result / "submission.csv").id.tolist() == dataset.sample.id.tolist()
    folder = runs["cat_te"]
    table = pd.read_csv(folder / "oof.csv")
    table.loc[0, "fold"] = (table.loc[0, "fold"] + 1) % 5
    table.to_csv(folder / "oof.csv", index=False)
    with pytest.raises(ValueError, match="Fold mismatch"):
        read_pair(folder, "cat_te", dataset, fold_ids(dataset.y))


@pytest.mark.parametrize("name", ["xgb_amount", "lgb_time"])
def test_holdout(dataset, name):
    folder = train(name, quick=True, data=dataset)
    assert len(pd.read_csv(folder / "validation.csv")) == 200
    assert not (folder / "oof.csv").exists()
    assert len(pd.read_csv(folder / "submission.csv")) == 200
