"""Window slicing and navigation logic for time-series IMU data."""

from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass(frozen=True)
class WindowBounds:
    start_ns: int  # epoch nanoseconds
    end_ns: int
    index: int
    total: int


def compute_day_windows(
    day_df: pl.DataFrame,
    ts_col: str,
    window_minutes: float,
) -> list[WindowBounds]:
    """Compute contiguous window boundaries for a single day.

    Does NOT slice data — returns bounds only. Slicing happens on-demand.
    """
    ts_epoch = day_df[ts_col].dt.epoch("ns")
    t_min = int(ts_epoch.min())
    t_max = int(ts_epoch.max())

    if t_min == t_max:
        return [WindowBounds(t_min, t_max, 0, 1)]

    window_ns = int(window_minutes * 60 * 1_000_000_000)
    duration_ns = t_max - t_min

    n_windows = max(1, int(np.ceil(duration_ns / window_ns)))
    bounds = []
    for i in range(n_windows):
        start = t_min + i * window_ns
        end = min(t_min + (i + 1) * window_ns, t_max)
        bounds.append(WindowBounds(start, end, i, n_windows))
    return bounds


def slice_window(
    day_df: pl.DataFrame,
    ts_col: str,
    bounds: WindowBounds,
) -> pl.DataFrame:
    """Extract rows belonging to a single window from an already-collected day DF."""
    ts_epoch = day_df[ts_col].dt.epoch("ns")
    mask = (ts_epoch >= bounds.start_ns) & (ts_epoch < bounds.end_ns)
    if bounds.index == bounds.total - 1:
        mask = mask | (ts_epoch == bounds.end_ns)
    return day_df.filter(mask)


def window_to_numpy(
    wdf: pl.DataFrame,
    cols: list[str],
) -> dict[str, np.ndarray]:
    """Convert selected columns to numpy arrays for computation."""
    return {c: wdf[c].to_numpy() for c in cols if c in wdf.columns}


def window_timestamps_s(wdf: pl.DataFrame, ts_col: str) -> np.ndarray:
    """Return timestamps as float seconds relative to window start."""
    ts_epoch = wdf[ts_col].dt.epoch("ns").to_numpy().astype(np.int64)
    return (ts_epoch - ts_epoch[0]) / 1e9
