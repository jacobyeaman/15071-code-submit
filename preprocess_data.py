"""Preprocess airline delay data for the project.

This script keeps the original numeric features, engineers the proposal
features, adds a month_day feature, and one-hot encodes all string columns.
"""

from __future__ import annotations

import argparse
import math
import os
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, **_: object):
        """Fallback iterator when tqdm is unavailable."""

        return iterable


def estimate_total_chunks(input_path: Path, chunksize: int) -> int | None:
    """Estimate chunk count from file line count for progress bars."""

    try:
        with input_path.open("rb") as source:
            row_count = sum(1 for _ in source) - 1
    except OSError:
        return None

    if row_count <= 0:
        return 0

    return math.ceil(row_count / chunksize)


def parse_crs_time(value: object) -> float:
    """Convert CRS-style HHMM values into minutes since midnight."""

    if pd.isna(value):
        return np.nan

    try:
        time_value = int(float(value))
    except (TypeError, ValueError):
        return np.nan

    if time_value == 2400:
        return 0.0

    hours, minutes = divmod(time_value, 100)
    if hours > 23 or minutes > 59:
        return np.nan

    return float(hours * 60 + minutes)


def parse_crs_time_series(series: pd.Series) -> pd.Series:
    """Vectorized conversion of CRS-style HHMM values to minutes since midnight."""

    raw = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
    time_value = np.trunc(raw)
    hours = np.floor_divide(time_value, 100)
    minutes = np.mod(time_value, 100)

    is_2400 = time_value == 2400
    valid_standard = (
        ~np.isnan(time_value)
        & (hours >= 0)
        & (hours <= 23)
        & (minutes >= 0)
        & (minutes <= 59)
    )

    out = np.full(len(series), np.nan, dtype=np.float64)
    out[valid_standard] = hours[valid_standard] * 60 + minutes[valid_standard]
    out[is_2400] = 0.0
    return pd.Series(out, index=series.index)


def cyclical_encode(series: pd.Series, period: int, zero_based: bool) -> tuple[pd.Series, pd.Series]:
    """Return sine and cosine encodings for a cyclical variable."""

    values = pd.to_numeric(series, errors="coerce")
    if zero_based:
        normalized = values / period
    else:
        normalized = (values - 1) / period

    angle = 2 * np.pi * normalized
    return np.sin(angle), np.cos(angle)


def build_scheduled_datetime(df: pd.DataFrame, minutes_since_midnight: pd.Series | None = None) -> pd.Series:
    """Build a scheduled departure timestamp from the available date/time fields."""

    year = pd.to_numeric(df["Year"], errors="coerce")
    month = pd.to_numeric(df["Month"], errors="coerce")
    day = pd.to_numeric(df["DayofMonth"], errors="coerce")
    if minutes_since_midnight is None:
        minutes_since_midnight = parse_crs_time_series(df["CRSDepTime"])

    hour = np.floor(minutes_since_midnight / 60)
    minute = minutes_since_midnight % 60

    return pd.to_datetime(
        {
            "year": year,
            "month": month,
            "day": day,
            "hour": hour,
            "minute": minute,
        },
        errors="coerce",
    )


def add_route_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Create a combined route feature from Origin and Dest."""

    origin = df["Origin"].astype("string")
    dest = df["Dest"].astype("string")
    route = origin + "_" + dest
    route = route.where(origin.notna() & dest.notna())
    df["Route"] = route
    return df


def add_month_day_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Create a combined month_day feature from Month and DayofMonth."""

    month = pd.to_numeric(df["Month"], errors="coerce")
    day = pd.to_numeric(df["DayofMonth"], errors="coerce")

    month_str = month.round().astype("Int64").astype("string").str.zfill(2)
    day_str = day.round().astype("Int64").astype("string").str.zfill(2)
    month_day = month_str + "_" + day_str
    month_day = month_day.where(month.notna() & day.notna())
    df["month_day"] = month_day
    return df


def compute_centered_window_counts(times: np.ndarray) -> np.ndarray:
    """Compute centered +/-30 minute counts for a sorted or unsorted minute array."""

    if len(times) == 0:
        return np.empty(0, dtype=np.float64)

    valid_mask = ~np.isnan(times)
    counts = np.full(len(times), np.nan, dtype=np.float64)
    if not valid_mask.any():
        return counts

    valid_positions = np.flatnonzero(valid_mask)
    valid_times = times[valid_mask]
    order = np.argsort(valid_times, kind="mergesort")
    sorted_times = valid_times[order]

    left = np.searchsorted(sorted_times, sorted_times - 30, side="left")
    right = np.searchsorted(sorted_times, sorted_times + 30, side="right")
    sorted_counts = right - left

    counts[valid_positions[order]] = sorted_counts
    return counts


def add_rolling_origin_departures(
    df: pd.DataFrame,
    scheduled_minutes: pd.Series | None = None,
) -> pd.DataFrame:
    """Count same-origin departures within a 60-minute centered window."""

    if scheduled_minutes is None:
        scheduled_minutes = parse_crs_time_series(df["CRSDepTime"])

    scheduled_dt = build_scheduled_datetime(df, minutes_since_midnight=scheduled_minutes)
    flight_date = scheduled_dt.dt.normalize()

    helper = pd.DataFrame(
        {
            "Origin": df["Origin"],
            "flight_date": flight_date,
            "scheduled_minutes": scheduled_minutes,
        },
        index=df.index,
    )

    rolling_counts = pd.Series(index=df.index, dtype="float64")

    for _, group in helper.groupby(["Origin", "flight_date"], dropna=False, sort=False):
        times = group["scheduled_minutes"].to_numpy(dtype=np.float64, copy=False)
        counts = compute_centered_window_counts(times)
        rolling_counts.loc[group.index] = counts

    df["Origin_Departures_60Min"] = rolling_counts
    return df


def build_rolling_lookup(
    input_path: Path,
    chunksize: int,
    total_chunks: int | None = None,
) -> dict[tuple[str, int, int, int, int], int]:
    """Create an exact lookup for centered 60-minute origin departure counts."""

    minute_counts: dict[tuple[str, int, int, int], Counter[int]] = defaultdict(Counter)
    read_iter = pd.read_csv(
        input_path,
        na_values=["NA", ""],
        encoding="latin1",
        engine="c",
        on_bad_lines="skip",
        chunksize=chunksize,
        low_memory=True,
        usecols=["Origin", "Year", "Month", "DayofMonth", "CRSDepTime"],
    )

    for chunk in tqdm(read_iter, total=total_chunks, desc="Rolling lookup", unit="chunk"):
        year = pd.to_numeric(chunk["Year"], errors="coerce").round().astype("Int64")
        month = pd.to_numeric(chunk["Month"], errors="coerce").round().astype("Int64")
        day = pd.to_numeric(chunk["DayofMonth"], errors="coerce").round().astype("Int64")
        minute = parse_crs_time_series(chunk["CRSDepTime"])

        valid = (
            chunk["Origin"].notna()
            & year.notna()
            & month.notna()
            & day.notna()
            & minute.notna()
        )

        if not valid.any():
            continue

        helper = pd.DataFrame(
            {
                "Origin": chunk.loc[valid, "Origin"].astype(str),
                "Year": year[valid].astype(int),
                "Month": month[valid].astype(int),
                "DayofMonth": day[valid].astype(int),
                "Minute": minute[valid].astype(int),
            }
        )

        grouped = helper.groupby(["Origin", "Year", "Month", "DayofMonth", "Minute"], sort=False).size()
        for (origin, y, m, d, minute_value), count in grouped.items():
            minute_counts[(origin, y, m, d)][int(minute_value)] += int(count)

    rolling_lookup: dict[tuple[str, int, int, int, int], int] = {}
    for (origin, y, m, d), counter in minute_counts.items():
        arr = np.zeros(1440, dtype=np.int64)
        for minute_value, count in counter.items():
            if 0 <= minute_value < 1440:
                arr[minute_value] = count

        prefix = np.concatenate(([0], np.cumsum(arr)))
        for minute_value in range(1440):
            start = max(0, minute_value - 30)
            end = min(1439, minute_value + 30)
            window_count = int(prefix[end + 1] - prefix[start])
            if window_count > 0:
                rolling_lookup[(origin, y, m, d, minute_value)] = window_count

    return rolling_lookup


def collect_string_categories(
    input_path: Path,
    chunksize: int,
    total_chunks: int | None = None,
) -> dict[str, list[str]]:
    """Collect all observed categories for raw and engineered string columns."""

    categories: dict[str, set[str]] = defaultdict(set)
    read_iter = pd.read_csv(
        input_path,
        na_values=["NA", ""],
        encoding="latin1",
        engine="c",
        on_bad_lines="skip",
        chunksize=chunksize,
        low_memory=True,
    )

    for chunk in tqdm(read_iter, total=total_chunks, desc="Collect categories", unit="chunk"):
        chunk = add_route_feature(chunk)
        chunk = add_month_day_feature(chunk)
        string_cols = chunk.select_dtypes(include=["object", "string", "category"]).columns.tolist()

        for col in string_cols:
            values = chunk[col].dropna().astype(str).unique().tolist()
            categories[col].update(values)

    return {col: sorted(values) for col, values in categories.items()}


def add_rolling_from_lookup(
    df: pd.DataFrame,
    rolling_lookup: dict[tuple[str, int, int, int, int], int],
    scheduled_minutes: pd.Series | None = None,
) -> pd.DataFrame:
    """Apply precomputed centered 60-minute origin departure counts."""

    year = pd.to_numeric(df["Year"], errors="coerce").round().astype("Int64")
    month = pd.to_numeric(df["Month"], errors="coerce").round().astype("Int64")
    day = pd.to_numeric(df["DayofMonth"], errors="coerce").round().astype("Int64")
    if scheduled_minutes is None:
        scheduled_minutes = parse_crs_time_series(df["CRSDepTime"])
    minute = scheduled_minutes.round().astype("Int64")

    counts = np.full(len(df), np.nan, dtype=float)
    valid = (
        df["Origin"].notna()
        & year.notna()
        & month.notna()
        & day.notna()
        & minute.notna()
    )

    if valid.any():
        idx = np.flatnonzero(valid.to_numpy())
        origins = df.loc[valid, "Origin"].astype(str).to_numpy()
        years = year[valid].astype(int).to_numpy()
        months = month[valid].astype(int).to_numpy()
        days = day[valid].astype(int).to_numpy()
        minutes = minute[valid].astype(int).to_numpy()

        for out_idx, origin, y, m, d, minute_value in zip(idx, origins, years, months, days, minutes):
            counts[out_idx] = rolling_lookup.get((origin, y, m, d, minute_value), np.nan)

    df["Origin_Departures_60Min"] = counts
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add proposal features while preserving the original numeric columns."""

    df = df.copy()

    scheduled_minutes = parse_crs_time_series(df["CRSDepTime"])
    df["Hour"] = np.floor(scheduled_minutes / 60)

    df = add_route_feature(df)
    df = add_month_day_feature(df)
    df = add_rolling_origin_departures(df, scheduled_minutes=scheduled_minutes)

    day_sin, day_cos = cyclical_encode(df["DayOfWeek"], period=7, zero_based=False)
    month_sin, month_cos = cyclical_encode(df["Month"], period=12, zero_based=False)
    hour_sin, hour_cos = cyclical_encode(df["Hour"], period=24, zero_based=True)

    df["DayOfWeek_sin"] = day_sin
    df["DayOfWeek_cos"] = day_cos
    df["Month_sin"] = month_sin
    df["Month_cos"] = month_cos
    df["Hour_sin"] = hour_sin
    df["Hour_cos"] = hour_cos

    return df


def engineer_features_with_lookup(
    df: pd.DataFrame,
    rolling_lookup: dict[tuple[str, int, int, int, int], int],
) -> pd.DataFrame:
    """Add proposal features with a precomputed rolling lookup for scalability."""

    df = df.copy()

    scheduled_minutes = parse_crs_time_series(df["CRSDepTime"])
    df["Hour"] = np.floor(scheduled_minutes / 60)

    df = add_route_feature(df)
    df = add_month_day_feature(df)
    df = add_rolling_from_lookup(df, rolling_lookup, scheduled_minutes=scheduled_minutes)

    day_sin, day_cos = cyclical_encode(df["DayOfWeek"], period=7, zero_based=False)
    month_sin, month_cos = cyclical_encode(df["Month"], period=12, zero_based=False)
    hour_sin, hour_cos = cyclical_encode(df["Hour"], period=24, zero_based=True)

    df["DayOfWeek_sin"] = day_sin
    df["DayOfWeek_cos"] = day_cos
    df["Month_sin"] = month_sin
    df["Month_cos"] = month_cos
    df["Hour_sin"] = hour_sin
    df["Hour_cos"] = hour_cos

    return df


def preprocess_data(input_path: Path, output_path: Path) -> pd.DataFrame:
    """Run the full preprocessing pipeline and write the processed data."""

    df = pd.read_csv(
        input_path,
        na_values=["NA", ""],
        encoding="latin1",
        engine="python",
    )
    df = engineer_features(df)
    df.to_csv(output_path, index=False)
    return df


_WORKER_LOOKUP: dict[tuple[str, int, int, int, int], int] | None = None


def _worker_init(lookup: dict[tuple[str, int, int, int, int], int] | None) -> None:
    global _WORKER_LOOKUP
    _WORKER_LOOKUP = lookup


def _transform_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    if _WORKER_LOOKUP is None:
        return engineer_features(chunk)
    return engineer_features_with_lookup(chunk, _WORKER_LOOKUP)


def preprocess_data_chunked(
    input_path: Path,
    output_path: Path,
    chunksize: int,
    use_global_lookup: bool = False,
    workers: int = 1,
    total_chunks: int | None = None,
) -> None:
    """Run scalable chunked preprocessing for very large CSV files."""

    if output_path.exists():
        output_path.unlink()

    rolling_lookup = None
    if use_global_lookup:
        print("Building rolling lookup...")
        rolling_lookup = build_rolling_lookup(input_path, chunksize, total_chunks=total_chunks)

    print(f"Transforming and writing chunks (workers={workers})...")
    read_iter = pd.read_csv(
        input_path,
        na_values=["NA", ""],
        encoding="latin1",
        engine="c",
        on_bad_lines="skip",
        chunksize=chunksize,
        low_memory=True,
    )

    if workers <= 1:
        wrote_header = False
        for chunk in tqdm(read_iter, total=total_chunks, desc="Transform & write", unit="chunk"):
            transformed = _transform_chunk_serial(chunk, rolling_lookup)
            transformed.to_csv(output_path, mode="a", header=not wrote_header, index=False)
            wrote_header = True
        return

    inflight_limit = max(workers * 2, workers + 1)
    chunk_iter = iter(read_iter)
    pending: deque = deque()
    wrote_header = False

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_worker_init,
        initargs=(rolling_lookup,),
    ) as pool, tqdm(total=total_chunks, desc="Transform & write", unit="chunk") as pbar:
        try:
            while len(pending) < inflight_limit:
                pending.append(pool.submit(_transform_chunk, next(chunk_iter)))
        except StopIteration:
            pass

        while pending:
            transformed = pending.popleft().result()
            transformed.to_csv(output_path, mode="a", header=not wrote_header, index=False)
            wrote_header = True
            pbar.update(1)

            try:
                pending.append(pool.submit(_transform_chunk, next(chunk_iter)))
            except StopIteration:
                continue


def _transform_chunk_serial(
    chunk: pd.DataFrame,
    rolling_lookup: dict[tuple[str, int, int, int, int], int] | None,
) -> pd.DataFrame:
    if rolling_lookup is None:
        return engineer_features(chunk)
    return engineer_features_with_lookup(chunk, rolling_lookup)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preprocess airline delay data.")
    default_input = Path(__file__).resolve().parent / "data.csv"
    default_output = Path(__file__).resolve().parent / "preprocessed_data.csv"

    parser.add_argument("--input", type=Path, default=default_input, help="Path to the raw CSV file.")
    parser.add_argument("--output", type=Path, default=default_output, help="Path to write the processed CSV.")
    parser.add_argument("--chunksize", type=int, default=200_000, help="Chunk size for large-file processing.")
    parser.add_argument(
        "--chunked",
        dest="chunked",
        action="store_true",
        help="Force scalable chunked processing.",
    )
    parser.add_argument(
        "--no-chunked",
        dest="chunked",
        action="store_false",
        help="Force full in-memory processing (only for smaller files).",
    )
    parser.add_argument(
        "--global-rolling-lookup",
        dest="global_rolling_lookup",
        action="store_true",
        help="Use a two-pass global lookup for exact rolling counts. Higher memory use.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker processes for chunk transforms. Use 0 for os.cpu_count(). Default 1 (serial).",
    )
    parser.set_defaults(chunked=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    size_threshold_bytes = 1_000_000_000
    auto_chunked = args.input.exists() and args.input.stat().st_size >= size_threshold_bytes
    use_chunked = args.chunked if args.chunked is not None else auto_chunked

    workers = args.workers if args.workers > 0 else (os.cpu_count() or 1)

    if use_chunked:
        if args.chunked is None and auto_chunked:
            print("Large input detected; using chunked mode automatically.")
        total_chunks = estimate_total_chunks(args.input, args.chunksize)
        preprocess_data_chunked(
            args.input,
            args.output,
            args.chunksize,
            use_global_lookup=args.global_rolling_lookup,
            workers=workers,
            total_chunks=total_chunks,
        )
    else:
        preprocess_data(args.input, args.output)
    print(f"Wrote preprocessed data to {args.output}")


if __name__ == "__main__":
    main()