"""Plotly visualisations for actigraphy and circadian metrics."""

import plotly.graph_objects as go
import numpy as np

from features.actigraphy import ZAngleResult, M10L5Result


_LAYOUT = dict(
    template="plotly_white",
    height=280,
    margin=dict(l=60, r=20, t=40, b=40),
)


def plot_z_angle_timeseries(
    timestamps_s: np.ndarray,
    z_angle: np.ndarray,
    threshold: float = 30.0,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=timestamps_s,
            y=z_angle,
            mode="lines",
            name="z-angle",
            line=dict(color="#636EFA", width=1),
        )
    )
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Upright threshold ({threshold}°)",
    )
    fig.update_layout(
        title=dict(text="z-Angle w.r.t. x-y Plane", x=0.5),
        xaxis_title="Time (s)",
        yaxis_title="Angle (°)",
        **_LAYOUT,
    )
    return fig


def plot_z_angle_histogram(z_angle: np.ndarray) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(x=z_angle, nbinsx=60, marker_color="#636EFA")
    )
    fig.update_layout(
        title=dict(text="z-Angle Distribution", x=0.5),
        xaxis_title="Angle (°)",
        yaxis_title="Count",
        **_LAYOUT,
    )
    return fig


def plot_hourly_activity(
    m10l5: M10L5Result,
    m10_hours: int = 10,
    l5_hours: int = 5,
) -> go.Figure:
    """Bar chart of hourly activity with M10/L5 spans highlighted."""
    hourly = m10l5.hourly_activity
    hours = np.arange(len(hourly))

    fig = go.Figure()

    # Default bars
    colors = ["#B0BEC5"] * len(hourly)

    # Highlight M10 span
    m10_end = min(m10l5.M10_start_hour + m10_hours, len(hourly))
    for i in range(m10l5.M10_start_hour, m10_end):
        colors[i] = "#EF553B"

    # Highlight L5 span
    l5_end = min(m10l5.L5_start_hour + l5_hours, len(hourly))
    for i in range(m10l5.L5_start_hour, l5_end):
        colors[i] = "#636EFA"

    fig.add_trace(
        go.Bar(
            x=hours,
            y=hourly,
            marker_color=colors,
            text=[f"{v:.3f}" for v in hourly],
            textposition="outside",
            textfont=dict(size=8),
        )
    )

    fig.add_annotation(
        x=m10l5.M10_start_hour + m10_hours / 2,
        y=max(hourly) * 1.05,
        text=f"M10 = {m10l5.M10:.4f}",
        showarrow=False,
        font=dict(color="#EF553B", size=12),
    )
    fig.add_annotation(
        x=m10l5.L5_start_hour + l5_hours / 2,
        y=min(hourly) * 0.95,
        text=f"L5 = {m10l5.L5:.4f}",
        showarrow=False,
        font=dict(color="#636EFA", size=12),
    )

    fig.update_layout(
        title=dict(text="Hourly Activity (M10 red, L5 blue)", x=0.5),
        xaxis_title="Hour",
        yaxis_title="Mean ENMO",
        template="plotly_white",
        height=320,
        margin=dict(l=60, r=20, t=50, b=40),
    )
    return fig
