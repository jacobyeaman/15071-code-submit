"""Trivial baselines: predict 0, predict global mean, predict per-route mean."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from .config import REPORTS_DIR, TARGET
from .data import load_split, train_target_mean
from .metrics import evaluation_report


def predict_zero(n: int) -> np.ndarray:
    return np.zeros(n, dtype=np.float64)


def predict_mean(n: int, mean: float) -> np.ndarray:
    return np.full(n, mean, dtype=np.float64)


def fit_route_means(train_df: pd.DataFrame) -> tuple[dict[str, float], float]:
    global_mean = float(train_df[TARGET].mean())
    route_means = train_df.groupby("Route")[TARGET].mean().to_dict()
    return route_means, global_mean


def predict_route_mean(routes: pd.Series, route_means: dict[str, float], fallback: float) -> np.ndarray:
    return routes.map(route_means).fillna(fallback).to_numpy(dtype=np.float64)


def write_metrics_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute baseline metrics on validation split.")
    parser.add_argument("--sample", action="store_true", help="Use train_sample.parquet for fitting.")
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
        help="Split to score against. Use 'test' only for final reporting.",
    )
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "baseline_metrics.csv")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    print(f"Loading train (sample={args.sample}) and {args.split} splits...")
    train_df = load_split("train", sample=args.sample, columns=["Route", TARGET])
    eval_df = load_split(args.split, columns=["Route", TARGET])

    y_eval = eval_df[TARGET].to_numpy(dtype=np.float64)
    train_mean = train_target_mean(sample=args.sample)

    print(f"train_mean = {train_mean:.4f}")
    print(f"n_train = {len(train_df):,}, n_{args.split} = {len(y_eval):,}")

    rows = []

    print("Baseline: predict 0")
    pred = predict_zero(len(y_eval))
    rep = evaluation_report(y_eval, pred, train_mean)
    rows.append({"model": "predict_zero", **{k: v for k, v in rep.items() if k != "buckets"}})

    print("Baseline: predict global train mean")
    pred = predict_mean(len(y_eval), train_mean)
    rep = evaluation_report(y_eval, pred, train_mean)
    rows.append({"model": "predict_global_mean", **{k: v for k, v in rep.items() if k != "buckets"}})

    print("Baseline: predict per-route train mean")
    route_means, global_mean = fit_route_means(train_df)
    pred = predict_route_mean(eval_df["Route"], route_means, global_mean)
    rep = evaluation_report(y_eval, pred, train_mean)
    rows.append({"model": "predict_route_mean", **{k: v for k, v in rep.items() if k != "buckets"}})

    write_metrics_csv(args.output, rows)
    print(f"\nWrote {args.output}")
    for row in rows:
        print(f"  {row['model']:>20s}  MAE={row['mae']:.3f}  RMSE={row['rmse']:.3f}  OSR2={row['osr2']:.4f}")


if __name__ == "__main__":
    main()
