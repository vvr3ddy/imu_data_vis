"""File ingestion, parsing, and day segmentation for IMU datasets."""

import gzip
import io
from pathlib import Path

import polars as pl
import streamlit as st


def detect_compressed(filename: str) -> bool:
    return filename.endswith(".csv.gz")


@st.cache_resource
def load_lazy_frame(uploaded_file_bytes: bytes, filename: str) -> pl.LazyFrame:
    """Load CSV (or gzipped CSV) into a Polars LazyFrame."""
    if detect_compressed(filename):
        raw = gzip.decompress(uploaded_file_bytes)
        return pl.scan_csv(io.BytesIO(raw), infer_schema_length=10000)
    return pl.scan_csv(io.BytesIO(uploaded_file_bytes), infer_schema_length=10000)


@st.cache_data
def get_columns(_lf: pl.LazyFrame) -> list[str]:
    return _lf.collect_schema().names()


@st.cache_data
def validate_numeric_column(_lf: pl.LazyFrame, col: str) -> bool:
    schema = _lf.collect_schema()
    return schema[col].is_numeric()


def validate_timestamp_order(lf: pl.LazyFrame, ts_col: str) -> bool:
    """Check that timestamps are monotonically non-decreasing."""
    result = lf.select(
        (pl.col(ts_col).diff().null_count() == pl.len())
        .or_(pl.col(ts_col).is_sorted())
    ).collect()
    return result.item()


def parse_timestamp_column(lf: pl.LazyFrame, ts_col: str) -> pl.LazyFrame:
    """Try casting timestamp column to datetime. Returns modified LazyFrame."""
    schema = lf.collect_schema()
    dtype = schema[ts_col]
    if dtype == pl.Datetime:
        return lf
    if dtype == pl.Date:
        return lf.with_columns(pl.col(ts_col).cast(pl.Datetime("ms")))
    # Try string -> datetime
    return lf.with_columns(
        pl.col(ts_col)
        .str.strptime(pl.Datetime("ms"), "%Y-%m-%d %H:%M:%S%.f", strict=False)
        .alias(ts_col)
    )


@st.cache_data
def detect_days(
    _lf: pl.LazyFrame, ts_col: str
) -> tuple[list[str], pl.DataFrame]:
    """Detect distinct calendar days in the dataset.

    Returns:
        sorted list of date strings, and a small metadata frame with
        [date, row_count, start_ts, end_ts].
    """
    day_info = (
        _lf.with_columns(
            pl.col(ts_col).dt.date().alias("_date")
        )
        .group_by("_date")
        .agg(
            pl.len().alias("row_count"),
            pl.col(ts_col).min().alias("start_ts"),
            pl.col(ts_col).max().alias("end_ts"),
        )
        .sort("_date")
        .collect()
    )
    dates = day_info["_date"].cast(pl.String).to_list()
    return dates, day_info


def get_day_frame(
    lf: pl.LazyFrame, ts_col: str, date_str: str
) -> pl.LazyFrame:
    """Return a LazyFrame filtered to a single calendar day."""
    return lf.filter(
        pl.col(ts_col).dt.date().cast(pl.String) == date_str
    )


def collect_day(
    lf: pl.LazyFrame, ts_col: str, date_str: str
) -> pl.DataFrame:
    """Collect a single day's data into memory."""
    return get_day_frame(lf, ts_col, date_str).collect()
