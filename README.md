# Credit Card Fraud Detection | Kaggle Playground Series S6E11

[Competition](https://www.kaggle.com/competitions/playground-series-s6e11) · [Exploratory analysis](notebooks/01_eda.ipynb) · [Experiment results](reports/experiments.csv) · [Ensemble comparison](reports/ensemble.csv) · [14 original notebooks](notebooks/archive/)

This project compares CatBoost, LightGBM, and XGBoost for ranking credit card transactions by fraud risk. Fraud accounts for just 11,689 of the 699,960 training transactions (1.67%). We use ROC-AUC, the competition metric, and track average precision to see how well the models identify the rare positive class.

**Averaging the three models' ranks improved ROC-AUC over the strongest individual model in all five folds.** The repository includes the original experiments, six walkthrough notebooks, and a shared Python package for running the models locally or on Kaggle.

## Results

These figures come from the [original ensemble notebook](notebooks/archive/ensemble/ensemble.ipynb). They reflect internal validation. The team's final Kaggle submission and leaderboard scores are unconfirmed.

| Model | Pooled out-of-fold ROC-AUC | Mean ROC-AUC across 5 folds |
|---|---:|---:|
| CatBoost with target encoding (TE) | 0.950113 | 0.950152 |
| XGBoost TE + Optuna | 0.950161 | 0.950212 |
| LightGBM Digit TE v2 | 0.950476 | 0.950568 |
| **Equal-weight rank average** | **0.950727** | **0.950781** |

Each out-of-fold (OOF) prediction comes from a model trained without that row. Pooled ROC-AUC uses all OOF predictions together. Mean fold ROC-AUC gives each fold's score equal weight.

Of the [eight ensemble methods](reports/ensemble.csv), `hill_logit` achieved the highest mean fold ROC-AUC at 0.950805. Its lead over `equal_rank` was 0.000024, below the team's threshold of 0.00003 for preferring learned weights. The notebook therefore selected `equal_rank`, which gives each model one third of the total weight.

## Quick start

Use **Python 3.11 or later**. Download the [competition data](https://www.kaggle.com/competitions/playground-series-s6e11/data) and place the three CSV files in this directory at the repository root.

```text
playground-series-s6e11/
├── train.csv
├── test.csv
└── sample_submission.csv
```

### Windows PowerShell

Open PowerShell at the repository root. The setup script keeps the virtual environment, pip cache, and temporary files under `.venv/` on the same drive as the repository.

```powershell
.\scripts\setup.ps1
.\.venv\Scripts\python.exe -m fraud pipeline --quick
.\.venv\Scripts\python.exe -m fraud results --quick
```

### Linux and macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[notebooks,dev]"
python -m fraud pipeline --quick
python -m fraud results --quick
```

### Quick runs and full runs

| Mode | Training rows | Test rows | Boosting rounds per fold | Output directory |
|---|---:|---:|---|---|
| `--quick` | First 5,000 | First 1,000 | 12 | `outputs/quick/` |
| Full | 699,960 | 299,984 | Model preset | `outputs/full/` |

Quick mode checks the entire workflow from loading data to writing predictions. **Remove `--quick` to generate a complete submission.** Each run writes to a separate directory. The CLI prints the directory path and the final metrics.

## Notebook guide

Select the Python interpreter in `.venv` in VS Code. After running the PowerShell setup script, you can also select the `Python (Fraud S6E11)` kernel in Jupyter. The notebooks default to quick mode. Set `QUICK = False` consistently across the notebooks for a full run.

| Notebook | What it covers |
|---|---|
| [01 · Exploratory data analysis](notebooks/01_eda.ipynb) | Data quality, fraud rates, feature interactions, and train-test drift |
| [02 · CatBoost](notebooks/02_catboost.ipynb) | Baseline, Optuna tuning, frequency encoding, and target encoding |
| [03 · LightGBM](notebooks/03_lightgbm.ipynb) | Handcrafted features, digit-based target encoding, and two five-fold configurations |
| [04 · XGBoost](notebooks/04_xgboost.ipynb) | One-hot encoding, the contribution of each TE feature group, and Optuna tuning |
| [05 · Ensemble](notebooks/05_ensemble.ipynb) | Eight methods using log-odds or ranks, plus a separate blend of two LightGBM models |
| [06 · Results](notebooks/06_results.ipynb) | Historical results and comparisons across new runs |

Run notebooks 02–04 independently. Notebook 05 defaults to the latest completed run for each model. Check the `runs` mapping before blending if you have several versions. Notebook 06 can display the historical results before you train any models.

### Running on Kaggle

1. Run `python scripts/package_kaggle.py` in the project environment. It creates `dist/fraud-s6e11.zip` with the Python code, experiment configurations, and two results tables.
2. Extract the archive and attach its contents as a Kaggle input. Keep `src/`, `configs/`, and `reports/` at the same level. Attach the competition data and open the notebook you want to run. The Kaggle environment needs the dependencies listed in [pyproject.toml](pyproject.toml).
3. Each run writes to `/kaggle/working/outputs/`. If you train the models in separate sessions, attach their outputs to notebook 05 and point each entry in `runs` to the directory containing that model's `oof.csv` and `test.csv`.

## Command-line experiments

The following examples assume an active virtual environment. Each experiment name matches a JSON filename in [configs/](configs/) without the extension.

```bash
# Try individual models and feature groups
python -m fraud train xgb_baseline --quick
python -m fraud train lgb_raw --groups time cvv --quick

# Train CatBoost on a compatible GPU or run a new Optuna search
python -m fraud train cat_te --device gpu
python -m fraud train xgb_opt --trials 10

# Run either ensemble on the full dataset and inspect the results
python -m fraud pipeline --ensemble lightgbm
python -m fraud pipeline
python -m fraud results
```

The default pipeline trains `xgb_opt`, `lgb_v2`, and `cat_te` on CPU, then combines their predictions. The LightGBM pipeline assigns 20% to `lgb_te` and 80% to `lgb_v2`. For GPU training, run CatBoost or XGBoost separately with `train --device gpu` and supply the resulting directories to `blend`.

To reuse existing predictions, pass the full-run directories in **XGBoost, LightGBM, CatBoost** order. Replace each example path with the actual run directory.

```bash
python -m fraud blend outputs/full/xgb_opt-RUN outputs/full/lgb_v2-RUN outputs/full/cat_te-RUN
```

By default, training uses saved hyperparameters. The `--trials` option starts a new Optuna search using the search spaces in [tune.py](src/fraud/tune.py). The [original notebooks](notebooks/archive/) preserve the settings for each historical search.

### Path overrides

| Environment variable | Default |
|---|---|
| `FRAUD_DATA` | Search `playground-series-s6e11/`, `data/`, then the Kaggle competition input directories |
| `FRAUD_OUTPUT` | `outputs/` locally or `/kaggle/working/outputs/` on Kaggle |
| `FRAUD_CONFIGS` | `configs/` at the repository root |

## Repository layout

| Path | Contents |
|---|---|
| [src/fraud/](src/fraud/) | Data loading, validation, training, and output handling |
| [features/](src/fraud/features/) | Handcrafted features, frequency counts, numeric keys, and fold-specific target encoding |
| [models/](src/fraud/models/) | Training and prediction code for each model family |
| [ensemble/](src/fraud/ensemble/) | Prediction alignment by transaction ID, weight selection, and blending |
| [configs/](configs/) | 21 model presets and 2 ensemble configurations |
| [reports/](reports/) and [PLAN.md](PLAN.md) | Historical scores, experiment sources, and differences between versions |
| [tests/](tests/) | Tests on synthetic data and SHA-256 checks for the original notebooks |

## Outputs and validation

Every training run saves `config.json`, `metrics.json`, `folds.csv`, `test.csv`, and `submission.csv`.

- **80/20 holdout** runs save `validation.csv` and refit the model on the full training set.
- **Stratified five-fold cross-validation** uses seed 42 and saves `oof.csv`. XGBoost TE stores raw margins. CatBoost and LightGBM store probabilities.
- **Ensemble** runs align predictions by ID and check labels and fold assignments when available. They save `comparison.csv`, `weights.json`, and the selected `submission.csv`. The `equal_rank` submission contains normalized ranks in [0, 1]. These scores preserve ordering but do not estimate calibrated fraud probabilities.

### Reproducibility limits

- The standalone XGBoost Optuna notebook reports an OOF ROC-AUC of 0.950158. The XGBoost predictions used in the original ensemble scored 0.950161. The repository lacks the four original XGBoost and CatBoost prediction files. You can regenerate predictions or supply the original files using the [documented formats](PLAN.md).
- The original CatBoost TE and XGBoost TE runs used GPUs. Hardware, library versions, and the handling of tied scores can affect results.
- Ensemble validation reuses existing OOF predictions. Its scores may still reflect decisions made when tuning the base models.

## Tests

```bash
python -m pytest -q
ruff check src scripts tests
```

[GitHub Actions](.github/workflows/tests.yml) runs the tests on synthetic data. Git excludes the competition data, virtual environment, training outputs, and generated archives.

## References

- Yao Yan and Walter Reade, [Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11), Kaggle Playground Series S6E11.
- Masaya Kawamata, [Single XGB + TE Features](https://www.kaggle.com/code/masayakawamata/s6e11-single-xgb-te-features-cv-0-9504/notebook), the reference for target encoding in the original XGBoost notebooks.
