"""Plotly charts for feature visualization."""

import plotly.graph_objects as go
import numpy as np

from features.time_domain import MagnitudeFeatures, VariabilityFeatures
from features.frequency_domain import FrequencyFeatures
from features.proxies import ProxyScoreResult, SubWindow


def plot_enmo_histogram(enmo: np.ndarray) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=enmo, nbinsx=50, marker_color="#636EFA"))
    fig.update_layout(
        title=dict(text="ENMO Distribution", x=0.5),
        xaxis_title="ENMO (g)",
        yaxis_title="Count",
        template="plotly_white",
        height=280,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    return fig


def plot_rolling_variance(
    timestamps_s: np.ndarray,
    rolling_std: np.ndarray,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=timestamps_s,
            y=rolling_std,
            mode="lines",
            name="Rolling Std",
            line=dict(color="#EF553B", width=1),
        )
    )
    fig.update_layout(
        title=dict(text="Rolling Standard Deviation", x=0.5),
        xaxis_title="Time (s)",
        yaxis_title="Std Dev",
        template="plotly_white",
        height=280,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    return fig


def plot_mad_distribution(mad_series: np.ndarray) -> go.Figure:
    valid = mad_series[~np.isnan(mad_series)]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=valid, nbinsx=50, marker_color="#00CC96"))
    fig.update_layout(
        title=dict(text="MAD Distribution", x=0.5),
        xaxis_title="MAD",
        yaxis_title="Count",
        template="plotly_white",
        height=280,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    return fig


def plot_psd(freqs: np.ndarray, psd: np.ndarray) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=freqs,
            y=psd,
            mode="lines",
            name="PSD",
            line=dict(color="#AB63FA", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(171, 99, 250, 0.08)",
        )
    )
    fig.update_layout(
        title=dict(text="Power Spectral Density (Welch)", x=0.5),
        xaxis_title="Frequency (Hz)",
        yaxis_title="PSD (g²/Hz)",
        template="plotly_white",
        height=280,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    fig.update_yaxes(tickformat=".2e")
    # Shade standard bands
    fig.add_vrect(x0=0.1, x1=1.0, fillcolor="blue", opacity=0.04, layer="below")
    fig.add_vrect(x0=1.0, x1=3.0, fillcolor="red", opacity=0.04, layer="below")
    fig.add_vrect(x0=3.0, x1=10.0, fillcolor="green", opacity=0.04, layer="below")
    return fig


def plot_band_power(band_power: dict[str, float]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=list(band_power.keys()),
            y=list(band_power.values()),
            marker_color=["#636EFA", "#EF553B", "#00CC96"],
            text=[f"{v:.4e}" for v in band_power.values()],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=dict(text="Band Power", x=0.5),
        xaxis_title="Frequency Band",
        yaxis_title="Power (g²)",
        template="plotly_white",
        height=280,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    return fig


def plot_proxy_timeseries(
    timestamps_s: np.ndarray,
    result: ProxyScoreResult,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=timestamps_s,
            y=result.proxy_score,
            mode="lines",
            name="Proxy Score",
            line=dict(color="#FFA15A", width=1),
        )
    )
    fig.add_hline(
        y=result.threshold_90p,
        line_dash="dash",
        line_color="red",
        annotation_text="90th percentile",
    )
    fig.update_layout(
        title=dict(text="Proxy Importance Score", x=0.5),
        xaxis_title="Time (s)",
        yaxis_title="Score",
        template="plotly_white",
        height=300,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    return fig


def plot_proxy_histogram(proxy_score: np.ndarray) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=proxy_score, nbinsx=50, marker_color="#FFA15A"))
    fig.update_layout(
        title=dict(text="Proxy Score Distribution", x=0.5),
        xaxis_title="Score",
        yaxis_title="Count",
        template="plotly_white",
        height=280,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    return fig


def plot_sub_window_ranking(
    subs: list[SubWindow], sample_rate_hz: float
) -> go.Figure:
    labels = [f"{s.start_idx/sample_rate_hz:.1f}–{s.end_idx/sample_rate_hz:.1f}s" for s in subs]
    scores = [s.mean_score for s in subs]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=scores,
            marker_color="#FF6692",
        )
    )
    fig.update_layout(
        title=dict(text="Top-K Most Active Sub-Windows", x=0.5),
        xaxis_title="Sub-Window",
        yaxis_title="Mean Proxy Score",
        template="plotly_white",
        height=280,
        margin=dict(l=60, r=20, t=40, b=60),
    )
    return fig
