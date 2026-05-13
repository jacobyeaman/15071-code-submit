"""Train Ridge regression on engineered + encoded features.

Tunes alpha on validation. Optionally fits a second model on arcsinh(target) and
keeps whichever scores better on validation MAE. Saves the winning pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from .config import MODELS_DIR, REPORTS_DIR, SEED
from .data import build_preprocessor, load_split, split_X_y, train_target_mean
from .metrics import evaluation_report

ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]


def fit_one(X_train, y_train, alpha: float) -> Pipeline:
    pipe = Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=True, high_card_strategy="target")),
            ("model", Ridge(alpha=alpha, random_state=SEED)),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe


def tune_alpha(
    X_train, y_train, X_val, y_val, train_mean: float
) -> tuple[Pipeline, float, list[dict]]:
    """Try every alpha in ALPHA_GRID; return the best by validation MAE."""

    rows: list[dict] = []
    best_pipe = None
    best_alpha = None
    best_mae = float("inf")

    for alpha in ALPHA_GRID:
        print(f"  fitting Ridge(alpha={alpha})...")
        pipe = fit_one(X_train, y_train, alpha)
        preds = pipe.predict(X_val)
        rep = evaluation_report(y_val, preds, train_mean)
        rows.append(
            {
                "alpha": alpha,
                **{k: v for k, v in rep.items() if k != "buckets"},
            }
        )
        print(f"    val MAE={rep['mae']:.3f}  RMSE={rep['rmse']:.3f}  OSR2={rep['osr2']:.4f}")
        if rep["mae"] < best_mae:
            best_mae = rep["mae"]
            best_alpha = alpha
            best_pipe = pipe

    assert best_pipe is not None and best_alpha is not None
    return best_pipe, best_alpha, rows


def fit_with_arcsinh(X_train, y_train, X_val, y_val, train_mean: float, alpha: float):
    """Same model, but on arcsinh-transformed target. Predictions are inverted."""

    y_train_t = np.arcsinh(y_train.to_numpy(dtype=np.float64))
    pipe = Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=True, high_card_strategy="target")),
            ("model", Ridge(alpha=alpha, random_state=SEED)),
        ]
    )
    pipe.fit(X_train, y_train_t)
    preds = np.sinh(pipe.predict(X_val))
    rep = evaluation_report(y_val, preds, train_mean)
    return pipe, rep


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Ridge regression.")
    parser.add_argument("--sample", action="store_true", help="Train on train_sample.parquet.")
    parser.add_argument(
        "--try-arcsinh",
        action="store_true",
        help="Also fit on arcsinh(target) and keep whichever wins on val MAE.",
    )
    parser.add_argument("--model-out", type=Path, default=MODELS_DIR / "linear.joblib")
    parser.add_argument("--metrics-out", type=Path, default=REPORTS_DIR / "linear_metrics.csv")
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

    print("Tuning alpha on raw target...")
    best_pipe, best_alpha, alpha_rows = tune_alpha(X_train, y_train, X_val, y_val, train_mean)
    best_preds = best_pipe.predict(X_val)
    best_rep = evaluation_report(y_val, best_preds, train_mean)
    final_choice = {"variant": "raw", "alpha": best_alpha, **{k: v for k, v in best_rep.items() if k != "buckets"}}

    if args.try_arcsinh:
        print(f"Fitting arcsinh(target) variant at best alpha={best_alpha}...")
        arcsinh_pipe, arcsinh_rep = fit_with_arcsinh(X_train, y_train, X_val, y_val, train_mean, best_alpha)
        print(
            f"  arcsinh val MAE={arcsinh_rep['mae']:.3f}  vs raw MAE={best_rep['mae']:.3f}"
        )
        if arcsinh_rep["mae"] < best_rep["mae"]:
            print("  arcsinh wins — saving arcsinh variant.")
            best_pipe = arcsinh_pipe
            final_choice = {
                "variant": "arcsinh",
                "alpha": best_alpha,
                **{k: v for k, v in arcsinh_rep.items() if k != "buckets"},
            }
        else:
            print("  raw wins — keeping raw variant.")

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": best_pipe, "variant": final_choice["variant"], "train_mean": train_mean},
        args.model_out,
    )
    write_csv(args.metrics_out, alpha_rows)

    summary_path = args.metrics_out.with_suffix(".best.json")
    summary_path.write_text(json.dumps(final_choice, indent=2))
    print(f"Saved model → {args.model_out}")
    print(f"Saved alpha sweep → {args.metrics_out}")
    print(f"Saved best summary → {summary_path}")


if __name__ == "__main__":
    main()
