"""Stream preprocessed_data.csv into train/val/test parquet splits.

Drops cancelled/diverted rows, NaN targets, and every column listed in
config.LEAKAGE_COLUMNS. Writes one parquet per split using ParquetWriter so
memory stays bounded.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, **_: object):
        return iterable

from .config import (
    DATA_DIR,
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    PREPROCESSED_CSV,
    SEED,
    TARGET,
    TEST_FILE,
    TEST_YEAR,
    TRAIN_FILE,
    TRAIN_SAMPLE_FILE,
    TRAIN_YEARS,
    VAL_FILE,
    VAL_YEAR,
)

KEEP_COLUMNS = list(dict.fromkeys(FEATURE_COLUMNS + [TARGET, "Year", "Cancelled", "Diverted"]))


def filter_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """Drop cancelled/diverted/NaN-target rows and select feature+target+Year columns."""

    if "Cancelled" in chunk.columns:
        chunk = chunk[chunk["Cancelled"].fillna(0).astype(float) != 1]
    if "Diverted" in chunk.columns:
        chunk = chunk[chunk["Diverted"].fillna(0).astype(float) != 1]

    chunk = chunk.dropna(subset=[TARGET])

    available = [c for c in FEATURE_COLUMNS + [TARGET, "Year"] if c in chunk.columns]
    chunk = chunk[available]

    leaked = set(chunk.columns) & set(LEAKAGE_COLUMNS)
    if leaked:
        raise RuntimeError(f"Leakage columns slipped through: {leaked}")

    return chunk


def route_for_year(year: int) -> str | None:
    if year in TRAIN_YEARS:
        return "train"
    if year == VAL_YEAR:
        return "val"
    if year == TEST_YEAR:
        return "test"
    return None


def open_writer(path: Path, schema: pa.Schema) -> pq.ParquetWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    return pq.ParquetWriter(path, schema, compression="snappy")


def write_splits(
    input_csv: Path,
    out_dir: Path,
    chunksize: int,
    sample_frac: float | None,
) -> dict[str, int]:
    """Stream the CSV and route each chunk's rows to the correct split parquet."""

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    writers: dict[str, pq.ParquetWriter] = {}
    sample_writer: pq.ParquetWriter | None = None
    counts: dict[str, int] = {"train": 0, "val": 0, "test": 0, "train_sample": 0, "skipped_year": 0}

    paths = {
        "train": out_dir / TRAIN_FILE,
        "val": out_dir / VAL_FILE,
        "test": out_dir / TEST_FILE,
    }
    sample_path = out_dir / TRAIN_SAMPLE_FILE

    for path in list(paths.values()) + [sample_path]:
        if path.exists():
            path.unlink()

    read_iter = pd.read_csv(
        input_csv,
        na_values=["NA", ""],
        encoding="latin1",
        engine="c",
        on_bad_lines="skip",
        chunksize=chunksize,
        low_memory=True,
    )

    schema: pa.Schema | None = None

    for chunk in tqdm(read_iter, desc="Prepare splits", unit="chunk"):
        chunk = filter_chunk(chunk)
        if chunk.empty:
            continue

        chunk["__split__"] = chunk["Year"].apply(route_for_year)
        skipped = chunk[chunk["__split__"].isna()]
        counts["skipped_year"] += len(skipped)
        chunk = chunk[chunk["__split__"].notna()]

        for split_name, group in chunk.groupby("__split__", sort=False):
            group = group.drop(columns="__split__")
            table = pa.Table.from_pandas(group, preserve_index=False)

            if schema is None:
                schema = table.schema

            writer = writers.get(split_name)
            if writer is None:
                writer = open_writer(paths[split_name], schema)
                writers[split_name] = writer
            writer.write_table(table)
            counts[split_name] += len(group)

            if sample_frac and split_name == "train":
                mask = rng.random(len(group)) < sample_frac
                if mask.any():
                    sample_table = pa.Table.from_pandas(
                        group.loc[mask], preserve_index=False
                    )
                    if sample_writer is None:
                        sample_writer = open_writer(sample_path, schema)
                    sample_writer.write_table(sample_table)
                    counts["train_sample"] += int(mask.sum())

    for w in writers.values():
        w.close()
    if sample_writer is not None:
        sample_writer.close()

    return counts


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prep modeling splits from preprocessed CSV.")
    parser.add_argument("--input", type=Path, default=PREPROCESSED_CSV)
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--chunksize", type=int, default=500_000)
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=0.05,
        help="Fraction of train rows to also write to train_sample.parquet. 0 to disable.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    sample_frac = args.sample_frac if args.sample_frac > 0 else None
    counts = write_splits(args.input, args.out_dir, args.chunksize, sample_frac)
    print("Row counts:")
    for split, n in counts.items():
        print(f"  {split:>14}: {n:,}")
    print(f"Wrote splits to {args.out_dir}")


if __name__ == "__main__":
    main()
