"""Evaluation metrics for delay regression."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .config import DELAY_BUCKETS


def _as_array(x: Iterable[float]) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def mae(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    y_true_arr = _as_array(y_true)
    y_pred_arr = _as_array(y_pred)
    return float(np.mean(np.abs(y_true_arr - y_pred_arr)))


def rmse(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    y_true_arr = _as_array(y_true)
    y_pred_arr = _as_array(y_pred)
    return float(np.sqrt(np.mean((y_true_arr - y_pred_arr) ** 2)))


def r2(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    y_true_arr = _as_array(y_true)
    y_pred_arr = _as_array(y_pred)
    sse = np.sum((y_true_arr - y_pred_arr) ** 2)
    sst = np.sum((y_true_arr - y_true_arr.mean()) ** 2)
    if sst == 0:
        return float("nan")
    return float(1.0 - sse / sst)


def osr2(y_true: Iterable[float], y_pred: Iterable[float], y_train_mean: float) -> float:
    """Out-of-sample R^2 using the training mean as the null model."""

    y_true_arr = _as_array(y_true)
    y_pred_arr = _as_array(y_pred)
    sse = np.sum((y_true_arr - y_pred_arr) ** 2)
    sst = np.sum((y_true_arr - y_train_mean) ** 2)
    if sst == 0:
        return float("nan")
    return float(1.0 - sse / sst)


def bucket_mae(
    y_true: Iterable[float],
    y_pred: Iterable[float],
    buckets: list[tuple[float, float]] | None = None,
) -> dict[str, dict[str, float]]:
    """MAE within true-value buckets — exposes calibration on the tail."""

    if buckets is None:
        buckets = DELAY_BUCKETS

    y_true_arr = _as_array(y_true)
    y_pred_arr = _as_array(y_pred)
    results: dict[str, dict[str, float]] = {}

    for low, high in buckets:
        mask = (y_true_arr >= low) & (y_true_arr < high)
        label = f"[{low}, {high})"
        if not mask.any():
            results[label] = {"count": 0, "mae": float("nan")}
            continue
        results[label] = {
            "count": int(mask.sum()),
            "mae": float(np.mean(np.abs(y_true_arr[mask] - y_pred_arr[mask]))),
        }
    return results


def evaluation_report(
    y_true: Iterable[float],
    y_pred: Iterable[float],
    y_train_mean: float,
) -> dict:
    """Bundle every metric we report into one dict."""

    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "osr2": osr2(y_true, y_pred, y_train_mean),
        "n": int(_as_array(y_true).size),
        "buckets": bucket_mae(y_true, y_pred),
    }
