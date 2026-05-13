"""Stream-sample rows from the large preprocessed CSV without loading it."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess_data import estimate_total_chunks

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, **_: object):
        return iterable


def sample_preprocessed_csv(
    input_path: Path,
    output_path: Path,
    n: int = 10_000,
    chunksize: int = 200_000,
    seed: int | None = 0,
) -> None:
    """Uniform random sample of n rows from a large CSV via streaming reservoir.

    Equivalent to assigning iid uniform keys to every row and keeping the top n
    by key — a sample without replacement that needs only one pass over the
    file and never holds more than ~(n + chunksize) rows in memory.
    """

    rng = np.random.default_rng(seed)
    reservoir: pd.DataFrame | None = None

    total_chunks = estimate_total_chunks(input_path, chunksize)
    reader = pd.read_csv(
        input_path,
        chunksize=chunksize,
        engine="c",
        low_memory=True,
        on_bad_lines="skip",
    )

    for chunk in tqdm(reader, total=total_chunks, desc="Sampling", unit="chunk"):
        chunk = chunk.assign(_key=rng.random(len(chunk)))
        reservoir = chunk if reservoir is None else pd.concat([reservoir, chunk], ignore_index=True)
        if len(reservoir) > n:
            reservoir = reservoir.nlargest(n, "_key")

    if reservoir is None or reservoir.empty:
        raise ValueError(f"No rows read from {input_path}")

    reservoir.drop(columns="_key").to_csv(output_path, index=False)


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Sample rows from preprocessed_data.csv.")
    parser.add_argument("--input", type=Path, default=root / "preprocessed_data.csv")
    parser.add_argument("--output", type=Path, default=root / "preprocessed_sample.csv")
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sample_preprocessed_csv(args.input, args.output, n=args.n, chunksize=args.chunksize, seed=args.seed)
    print(f"Wrote {args.n}-row sample to {args.output}")


if __name__ == "__main__":
    main()
