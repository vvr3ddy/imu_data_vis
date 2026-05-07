"""Cleaning and resampling utilities for IMU data."""

import numpy as np
import polars as pl


def remove_nulls(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Drop rows where any of the specified IMU columns are null."""
    return df.drop_nulls(subset=cols)


def remove_outliers_iqr(
    df: pl.DataFrame, cols: list[str], multiplier: float = 5.0
) -> pl.DataFrame:
    """Remove statistical outliers using IQR with generous multiplier.

    Default multiplier=5.0 keeps genuine high-intensity motion.
    """
    exprs = []
    for c in cols:
        q1 = pl.col(c).quantile(0.25)
        q3 = pl.col(c).quantile(0.75)
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        exprs.append(pl.col(c).is_between(lower, upper))
    combined = exprs[0]
    for e in exprs[1:]:
        combined = combined & e
    return df.filter(combined)


def estimate_sample_rate_hz(ts_col: pl.Series) -> float:
    """Estimate sample rate from timestamp diffs."""
    diffs = ts_col.diff().drop_nulls()

    if diffs.len() == 0:
        return 0.0

    # Convert to nanoseconds (works for Polars Duration)
    median_diff_ns = diffs.dt.total_nanoseconds().median()

    if median_diff_ns is None or median_diff_ns <= 0:
        return 0.0

    return 1_000_000_000.0 / float(median_diff_ns)


def resample_uniform(
    df: pl.DataFrame, ts_col: str, target_hz: float
) -> pl.DataFrame:
    """Resample to uniform time grid at target_hz.

    Linear interpolation for numeric columns. Drops non-numeric columns
    except the timestamp.
    """
    ts = df[ts_col].to_numpy()
    if len(ts) < 2:
        return df

    t_start = ts[0]
    t_end = ts[-1]
    step_ns = int(1_000_000_000 / target_hz)
    new_ts = np.arange(t_start, t_end, step_ns)

    schema = df.schema
    numeric_cols = [
        c for c in schema
        if c != ts_col and schema[c].is_numeric()
    ]

    new_cols = {ts_col: new_ts}
    for c in numeric_cols:
        old_vals = df[c].cast(pl.Float64).to_numpy()
        new_vals = np.interp(new_ts, ts, old_vals)
        new_cols[c] = new_vals

    result = pl.DataFrame(new_cols)
    # Preserve original dtypes where possible
    for c in numeric_cols:
        if schema[c] == pl.Float32:
            result = result.with_columns(pl.col(c).cast(pl.Float32))
    return result
