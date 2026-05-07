"""Plotly time-series charts for IMU data."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots

import numpy as np
import polars as pl


def _to_datetime_str(ts_series: pl.Series) -> list[str]:
    """Convert a Polars datetime Series to ISO strings for Plotly."""
    return ts_series.cast(pl.String).to_list()


def plot_imu_signals(
    df: pl.DataFrame,
    ts_col: str,
    accel_cols: list[str] | None,
    gyro_cols: list[str] | None,
) -> tuple[go.Figure | None, go.Figure | None]:
    """Create synchronized accel and gyro Plotly figures.

    Returns (accel_fig, gyro_fig). Either may be None if columns not provided.
    """
    x_vals = _to_datetime_str(df[ts_col])

    accel_fig = None
    gyro_fig = None

    if accel_cols:
        accel_fig = _make_signal_figure(
            x_vals, df, accel_cols, title="Accelerometer", y_label="m/s²"
        )

    if gyro_cols:
        gyro_fig = _make_signal_figure(
            x_vals, df, gyro_cols, title="Gyroscope", y_label="rad/s"
        )

    return accel_fig, gyro_fig


def _make_signal_figure(
    x_vals: list[str],
    df: pl.DataFrame,
    cols: list[str],
    title: str,
    y_label: str,
) -> go.Figure:
    colors = ["#636EFA", "#EF553B", "#00CC96"]
    fig = go.Figure()
    for i, c in enumerate(cols):
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=df[c].to_list(),
                mode="lines",
                name=c,
                line=dict(color=colors[i % len(colors)], width=1),
            )
        )
    fig.update_layout(
        title=dict(text=title, x=0.5),
        xaxis_title="Time",
        yaxis_title=y_label,
        template="plotly_white",
        height=350,
        margin=dict(l=60, r=20, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_enmo_timeseries(
    timestamps_s: np.ndarray,
    enmo: np.ndarray,
    high_mask: np.ndarray | None = None,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=timestamps_s,
            y=enmo,
            mode="lines",
            name="ENMO",
            line=dict(color="#636EFA", width=1),
        )
    )
    if high_mask is not None and high_mask.any():
        fig.add_trace(
            go.Scatter(
                x=timestamps_s[high_mask],
                y=enmo[high_mask],
                mode="markers",
                name="Top 10%",
                marker=dict(color="red", size=3),
            )
        )
    fig.update_layout(
        title=dict(text="ENMO Time Series", x=0.5),
        xaxis_title="Time (s)",
        yaxis_title="ENMO (g)",
        template="plotly_white",
        height=300,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    return fig
