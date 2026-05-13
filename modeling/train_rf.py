"""Train Random Forest regression with RandomizedSearchCV on the train sample.

By design this runs on train_sample.parquet — full-data RF is impractical on a
laptop. Uses target encoding for Route (one-hot would explode the feature
dimension) and no scaling (trees don't care).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from .config import MODELS_DIR, NUMERIC_FEATURES, REPORTS_DIR, SEED
from .data import build_preprocessor, load_split, split_X_y, train_target_mean
from .metrics import evaluation_report

PARAM_DISTRIBUTIONS = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [None, 20, 30, 40],
    "model__min_samples_leaf": [1, 5, 20, 50],
    "model__max_features": ["sqrt", 0.3, 0.5],
}


def build_pipeline(n_jobs: int) -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=False, high_card_strategy="target")),
            (
                "model",
                RandomForestRegressor(random_state=SEED, n_jobs=n_jobs, verbose=1),
            ),
        ]
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def feature_importances_table(pipe: Pipeline) -> list[dict]:
    """Pull feature importances out of the fitted pipeline, with feature names."""

    model = pipe.named_steps["model"]
    prep = pipe.named_steps["prep"]
    try:
        names = list(prep.get_feature_names_out())
    except Exception:
        names = [f"f{i}" for i in range(len(model.feature_importances_))]

    rows = [
        {"feature": name, "importance": float(imp)}
        for name, imp in zip(names, model.feature_importances_)
    ]
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Random Forest regression.")
    parser.add_argument("--sample", action="store_true", default=True, help="Use train_sample.parquet (default).")
    parser.add_argument("--full", dest="sample", action="store_false", help="Use full train (NOT recommended).")
    parser.add_argument("--n-iter", type=int, default=10, help="Number of RandomizedSearchCV configurations.")
    parser.add_argument("--cv", type=int, default=3, help="CV folds inside RandomizedSearchCV.")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--model-out", type=Path, default=MODELS_DIR / "rf.joblib")
    parser.add_argument("--metrics-out", type=Path, default=REPORTS_DIR / "rf_metrics.csv")
    parser.add_argument(
        "--importances-out",
        type=Path,
        default=REPORTS_DIR / "rf_feature_importances.csv",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    print(f"Loading train (sample={args.sample}) and val splits...")
    train_df = load_split("train", sample=args.sample)
    val_df = load_split("val")
    X_train, y_train = split_X_y(train_df)
    X_val, y_val = split_X_y(val_df)
    train_mean = train_target_mean(sample=args.sample)
    print(f"n_train={len(X_train):,}  n_val={len(X_val):,}  train_mean={train_mean:.3f}")

    pipe = build_pipeline(n_jobs=args.n_jobs)

    print(f"Running RandomizedSearchCV: n_iter={args.n_iter}, cv={args.cv}...")
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=args.n_iter,
        cv=args.cv,
        scoring="neg_mean_absolute_error",
        n_jobs=1,  # outer parallelism off; trees parallelize internally via n_jobs
        random_state=SEED,
        verbose=2,
        refit=True,
    )
    search.fit(X_train, y_train)

    best_pipe = search.best_estimator_
    print(f"Best CV MAE: {-search.best_score_:.3f}")
    print(f"Best params: {search.best_params_}")

    val_preds = best_pipe.predict(X_val)
    val_rep = evaluation_report(y_val, val_preds, train_mean)
    print(f"Val MAE={val_rep['mae']:.3f}  RMSE={val_rep['rmse']:.3f}  OSR2={val_rep['osr2']:.4f}")

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": best_pipe, "variant": "raw", "train_mean": train_mean},
        args.model_out,
    )

    cv_rows = []
    for params, mean_score, std_score in zip(
        search.cv_results_["params"],
        search.cv_results_["mean_test_score"],
        search.cv_results_["std_test_score"],
    ):
        row = {"cv_mae": -float(mean_score), "cv_mae_std": float(std_score)}
        row.update({k: v for k, v in params.items()})
        cv_rows.append(row)
    cv_rows.sort(key=lambda r: r["cv_mae"])
    write_csv(args.metrics_out, cv_rows)

    importances = feature_importances_table(best_pipe)
    write_csv(args.importances_out, importances)

    summary = {
        "best_params": search.best_params_,
        "best_cv_mae": -float(search.best_score_),
        **{k: v for k, v in val_rep.items() if k != "buckets"},
    }
    summary_path = args.metrics_out.with_suffix(".best.json")
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"Saved model → {args.model_out}")
    print(f"Saved CV results → {args.metrics_out}")
    print(f"Saved importances → {args.importances_out}")
    print(f"Saved best summary → {summary_path}")


if __name__ == "__main__":
    main()
