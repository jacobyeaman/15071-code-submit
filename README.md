# Airline Traffic Delays (15.0711)

Greta Reitenbach, JT Toler, Jacob Yeaman
Professor Lu

Predicts `DepDelay` (minutes) for U.S. flights from the Data Expo 2009 on-time performance dataset.

## Repository Layout

- `preprocess_data.py` — feature-engineers the raw CSV.
- `sample_preprocessed.py` — streams a uniform random sample from the large engineered CSV.
- `modeling/` — splits, baselines, Ridge, Random Forest, and LightGBM training.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy pandas tqdm scikit-learn pyarrow joblib lightgbm
```

---

## Pipeline

### 1. Preprocess raw CSV → engineered CSV

Reads the raw airline CSV and writes `preprocessed_data.csv` with engineered features (`Hour`, `Route`, `month_day`, `Origin_Departures_60Min`, cyclical encodings).

```bash
python preprocess_data.py --input data.csv --workers 0
```

### 2. Prepare modeling splits

Streams the engineered CSV into `train.parquet` / `val.parquet` / `test.parquet` (split by `Year`), drops cancelled/diverted/NaN-target rows, and writes a deterministic train sample for fast iteration.

```bash
python -m modeling.prepare_modeling_data --sample-frac 0.05
```

### 3. Train baselines

Computes `predict 0`, `predict global mean`, and `predict per-route mean` baselines.

```bash
python -m modeling.train_baseline --sample
```

### 4. Train Ridge regression

Sweeps `alpha ∈ {0.01, 0.1, 1, 10, 100}` on the validation set and saves the best pipeline. Optionally also fits on `arcsinh(target)` and keeps whichever wins on val MAE.

```bash
python -m modeling.train_linear --sample --try-arcsinh
```

### 5. Train Random Forest

Runs `RandomizedSearchCV` over `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` on the train sample.

```bash
python -m modeling.train_rf --sample --n-iter 10 --cv 3
```

### 6. Train LightGBM

Runs `RandomizedSearchCV` over LightGBM hyperparameters on the train sample.

```bash
python -m modeling.train_lgbm --n-iter 5 --cv 2
```
