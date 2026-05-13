"""
Train LightGBM regression with RandomizedSearchCV on the train sample.

This mirrors train_rf.py but uses LGBMRegressor.

By design this ALWAYS runs on train_sample.parquet — full-data training is
not exposed here to avoid accidentally crashing a laptop. Uses target encoding
for Route and no scaling because tree models do not require scaled features.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from .config import MODELS_DIR, REPORTS_DIR, SEED
from .data import build_preprocessor, load_split, split_X_y, train_target_mean
from .metrics import evaluation_report


PARAM_DISTRIBUTIONS = {
    "model__n_estimators": [200, 300, 400],
    "model__num_leaves": [31, 63, 127],
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__min_child_samples": [50, 100, 200],
    "model__subsample": [0.8, 1.0],
    "model__colsample_bytree": [0.8, 1.0],
    "model__reg_lambda": [1.0, 5.0, 10.0],
}


def build_pipeline(n_jobs: int) -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=False, high_card_strategy="target")),
            (
                "model",
                LGBMRegressor(
                    objective="regression",
                    metric="mae",
                    random_state=SEED,
                    n_jobs=n_jobs,
                    force_col_wise=True,
                    verbosity=-1,
                ),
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
    parser = argparse.ArgumentParser(description="Train LightGBM regression on train_sample.parquet.")

    parser.add_argument("--n-iter", type=int, default=5, help="Number of RandomizedSearchCV configurations.")
    parser.add_argument("--cv", type=int, default=2, help="CV folds inside RandomizedSearchCV.")
    parser.add_argument("--n-jobs", type=int, default=-1, help="LightGBM parallelism.")
    parser.add_argument(
        "--try-arcsinh",
        action="store_true",
        help="Train on arcsinh-transformed target and convert predictions back with sinh.",
    )
    parser.add_argument("--max-train-rows", type=int, default=None, help="Optional row cap for fast smoke tests.")
    parser.add_argument("--max-val-rows", type=int, default=None, help="Optional validation row cap for fast smoke tests.")

    parser.add_argument("--model-out", type=Path, default=MODELS_DIR / "lgbm.joblib")
    parser.add_argument("--metrics-out", type=Path, default=REPORTS_DIR / "lgbm_metrics.csv")
    parser.add_argument(
        "--importances-out",
        type=Path,
        default=REPORTS_DIR / "lgbm_feature_importances.csv",
    )

    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    print("Loading train_sample and val splits...")
    train_df = load_split("train", sample=True)
    val_df = load_split("val")

    if args.max_train_rows is not None:
        train_df = train_df.head(args.max_train_rows)

    if args.max_val_rows is not None:
        val_df = val_df.head(args.max_val_rows)

    X_train, y_train = split_X_y(train_df)
    X_val, y_val = split_X_y(val_df)

    train_mean = train_target_mean(sample=True)

    print(f"n_train={len(X_train):,}  n_val={len(X_val):,}  train_mean={train_mean:.3f}")

    pipe = build_pipeline(n_jobs=args.n_jobs)

    print(f"Running RandomizedSearchCV: n_iter={args.n_iter}, cv={args.cv}...")

    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=args.n_iter,
        cv=args.cv,
        scoring="neg_mean_absolute_error",
        n_jobs=1,
        random_state=SEED,
        verbose=2,
        refit=True,
    )

    if args.try_arcsinh:
        print("Training on arcsinh-transformed target...")
        y_fit = np.arcsinh(y_train)
    else:
        y_fit = y_train

    search.fit(X_train, y_fit)

    best_pipe = search.best_estimator_

    print(f"Best CV MAE: {-search.best_score_:.3f}")
    print(f"Best params: {search.best_params_}")

    val_preds = best_pipe.predict(X_val)

    if args.try_arcsinh:
        val_preds = np.sinh(val_preds)

    val_rep = evaluation_report(y_val, val_preds, train_mean)

    print(
        f"Val MAE={val_rep['mae']:.3f}  "
        f"RMSE={val_rep['rmse']:.3f}  "
        f"OSR2={val_rep['osr2']:.4f}"
    )

    args.model_out.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "pipeline": best_pipe,
            "variant": "lightgbm_arcsinh" if args.try_arcsinh else "lightgbm_raw",
            "train_mean": train_mean,
        },
        args.model_out,
    )

    cv_rows = []
    for params, mean_score, std_score in zip(
        search.cv_results_["params"],
        search.cv_results_["mean_test_score"],
        search.cv_results_["std_test_score"],
    ):
        row = {
            "cv_mae": -float(mean_score),
            "cv_mae_std": float(std_score),
        }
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
