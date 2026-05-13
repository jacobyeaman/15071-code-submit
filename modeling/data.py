"""Shared data loading, splitting, and encoding helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from . import config
from .config import (
    FEATURE_COLUMNS,
    HIGH_CARD_CATEGORICAL,
    LOW_CARD_CATEGORICAL,
    NUMERIC_FEATURES,
    SEED,
    TARGET,
    TEST_FILE,
    TRAIN_FILE,
    TRAIN_SAMPLE_FILE,
    VAL_FILE,
)

SplitName = Literal["train", "val", "test"]

_SPLIT_FILES: dict[str, str] = {
    "train": TRAIN_FILE,
    "val": VAL_FILE,
    "test": TEST_FILE,
}


def split_path(split: SplitName, sample: bool = False, data_dir: Path | None = None) -> Path:
    base = data_dir if data_dir is not None else config.DATA_DIR
    if sample and split == "train":
        return base / TRAIN_SAMPLE_FILE
    return base / _SPLIT_FILES[split]


def load_split(
    split: SplitName,
    sample: bool = False,
    columns: list[str] | None = None,
    data_dir: Path | None = None,
) -> pd.DataFrame:
    """Load a parquet split. `columns=None` reads everything; pass a list to restrict."""

    path = split_path(split, sample=sample, data_dir=data_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing split file: {path}. Run prepare_modeling_data.py first."
        )
    return pd.read_parquet(path, columns=columns)


def split_X_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X with FEATURE_COLUMNS only, y as TARGET)."""

    missing = [c for c in FEATURE_COLUMNS + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Split is missing expected columns: {missing}")
    return df[FEATURE_COLUMNS].copy(), df[TARGET].copy()


def build_preprocessor(
    *,
    scale_numeric: bool = False,
    high_card_strategy: Literal["target", "drop"] = "target",
) -> ColumnTransformer:
    """ColumnTransformer for the modeling pipeline.

    scale_numeric=True for linear models; False for tree models.
    high_card_strategy='target' uses sklearn TargetEncoder (CV-internal, leakage-safe).
    """

    numeric_steps: list = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)

    low_card_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )

    transformers = [
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("low_card", low_card_pipeline, LOW_CARD_CATEGORICAL),
    ]

    if high_card_strategy == "target":
        high_card_pipeline = Pipeline(
            [
                ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
                ("encode", TargetEncoder(target_type="continuous", random_state=SEED)),
            ]
        )
        transformers.append(("high_card", high_card_pipeline, HIGH_CARD_CATEGORICAL))
    elif high_card_strategy == "drop":
        transformers.append(("high_card", "drop", HIGH_CARD_CATEGORICAL))
    else:
        raise ValueError(f"Unknown high_card_strategy: {high_card_strategy}")

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


def train_target_mean(sample: bool = False) -> float:
    """Mean of the target on the training split — needed for OSR^2."""

    df = load_split("train", sample=sample, columns=[TARGET])
    return float(df[TARGET].mean())
