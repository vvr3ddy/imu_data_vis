"""Plotly visualisations for signal decomposition results."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

from features.signal_decomposition import (
    WaveletComponents,
    EMDResult,
)


# ─────────────────────────────────────────────────────────────────────────────
# Wavelet plots
# ─────────────────────────────────────────────────────────────────────────────
def _pad_to_length(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Pad array with NaN at end to reach target length, or truncate."""
    if len(arr) < target_len:
        return np.pad(arr, (0, target_len - len(arr)), constant_values=np.nan)
    elif len(arr) > target_len:
        return arr[:target_len]
    return arr


def plot_wavelet_bands(
    timestamps_s: np.ndarray,
    wavelet_comps: WaveletComponents,
    selected_band: str | None = None,
) -> go.Figure:
    """
    Plot each wavelet sub-band (reconstructed) as a separate trace.
    If selected_band is given, highlight that band and dim others.
    """
    fig = go.Figure()

    colors = [
        "#636EFA",  # blue
        "#EF553B",  # red
        "#00CC96",  # green
        "#AB63FA",  # purple
        "#FFA15A",  # orange
        "#19D3F3",  # cyan
        "#FF6692",  # pink
    ]

    target_len = len(timestamps_s)

    for i, (label, recon) in enumerate(wavelet_comps.reconstructed.items()):
        color = colors[i % len(colors)]
        freq = wavelet_comps.wavelengths_hz[i] if i < len(wavelet_comps.wavelengths_hz) else None
        label_text = f"{label} (~{freq:.2f} Hz)" if freq else label
        y = _pad_to_length(recon, target_len)

        is_selected = selected_band is not None and label == selected_band
        opacity = 1.0 if selected_band is None else (1.0 if is_selected else 0.15)
        width = 2.0 if is_selected else 1.0

        fig.add_trace(
            go.Scatter(
                x=timestamps_s,
                y=y,
                mode="lines",
                name=label_text,
                line=dict(color=color, width=width),
                opacity=opacity,
            )
        )

    fig.update_layout(
        title=dict(
            text=f"Wavelet Decomposition — {wavelet_comps.wavelet.upper()} (level {wavelet_comps.level})",
            x=0.5,
        ),
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        template="plotly_white",
        height=450,
        margin=dict(l=60, r=20, t=80, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
    )
    return fig


def plot_wavelet_power_spectrum(wavelet_powers: dict[str, float]) -> go.Figure:
    """Bar chart of power in each wavelet sub-band."""
    labels = list(wavelet_powers.keys())
    values = list(wavelet_powers.values())
    colors = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A"][: len(labels)]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[f"{v:.4e}" for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=dict(text="Wavelet Band Power", x=0.5),
        xaxis_title="Wavelet Sub-Band",
        yaxis_title="Power (variance)",
        template="plotly_white",
        height=300,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# EMD / IMF plots
# ─────────────────────────────────────────────────────────────────────────────
def plot_imfs(timestamps_s: np.ndarray, emd_result: EMDResult) -> go.Figure:
    """
    Overlay all IMFs + residual in one multi-trace figure.
    IMFs are ordered high→low frequency.
    """
    fig = go.Figure()
    colors = [
        "#636EFA",
        "#EF553B",
        "#00CC96",
        "#AB63FA",
        "#FFA15A",
        "#19D3F3",
        "#FF6692",
    ]

    # Plot IMFs
    for i, imf in enumerate(emd_result.imfs):
        color = colors[i % len(colors)]
        fig.add_trace(
            go.Scatter(
                x=timestamps_s,
                y=imf.imf + i * 0.5,  # vertical offset for clarity
                mode="lines",
                name=f"IMF {i + 1}",
                line=dict(color=color, width=1),
            )
        )

    # Residual (offset again)
    if len(emd_result.residual) == len(timestamps_s):
        fig.add_trace(
            go.Scatter(
                x=timestamps_s,
                y=emd_result.residual + (len(emd_result.imfs) * 0.5),
                mode="lines",
                name="Residual",
                line=dict(color="black", width=1.5, dash="dash"),
            )
        )

    fig.update_layout(
        title=dict(text="EMD — Intrinsic Mode Functions (offset vertically)", x=0.5),
        xaxis_title="Time (s)",
        yaxis_title="Amplitude (offset)",
        template="plotly_white",
        height=400,
        margin=dict(l=60, r=20, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_imf_instantaneous_frequency(
    timestamps_s: np.ndarray,
    emd_result: EMDResult,
) -> go.Figure:
    """Plot instantaneous frequency for each IMF over time."""
    fig = go.Figure()
    colors = [
        "#636EFA",
        "#EF553B",
        "#00CC96",
        "#AB63FA",
        "#FFA15A",
        "#19D3F3",
        "#FF6692",
    ]

    for i, imf in enumerate(emd_result.imfs):
        if imf.instantaneous_freq is not None and len(imf.instantaneous_freq) == len(timestamps_s):
            color = colors[i % len(colors)]
            fig.add_trace(
                go.Scatter(
                    x=timestamps_s,
                    y=imf.instantaneous_freq,
                    mode="lines",
                    name=f"IMF {i + 1}",
                    line=dict(color=color, width=1),
                )
            )

    fig.update_layout(
        title=dict(text="Instantaneous Frequency (Hilbert)", x=0.5),
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
        template="plotly_white",
        height=350,
        margin=dict(l=60, r=20, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_imf_power_spectrum(emd_result: EMDResult) -> go.Figure:
    """Bar chart of power (variance) in each IMF."""
    powers = [imf.total_power for imf in emd_result.imfs]
    labels = [f"IMF {i + 1}" for i in range(len(powers))]
    colors = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A"][: len(powers)]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=powers,
            marker_color=colors,
            text=[f"{p:.4e}" for p in powers],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=dict(text="IMF Power Distribution", x=0.5),
        xaxis_title="IMF Component",
        yaxis_title="Power (variance)",
        template="plotly_white",
        height=300,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Combined summary
# ─────────────────────────────────────────────────────────────────────────────
def plot_decomposition_summary(
    signal: np.ndarray,
    sample_rate_hz: float,
    timestamps_s: np.ndarray,
    method: str = "wavelet",
) -> tuple[go.Figure, dict]:
    """
    Generate decomposition and return both summary figure and stats dict.
    """
    stats = {}

    if method == "wavelet":
        from features.signal_decomposition import wavelet_decompose, wavelet_band_powers
        comps = wavelet_decompose(signal, sample_rate_hz)
        wp = wavelet_band_powers(signal, sample_rate_hz)
        stats["bands"] = wp
        stats["dominant_band"] = dominant_wavelet_band(wp)
        stats["frequencies"] = comps.wavelengths_hz
        fig_bands = plot_wavelet_bands(timestamps_s, comps)
        fig_power = plot_wavelet_power_spectrum(wp)
        return fig_bands, fig_power, stats

    elif method == "emd":
        from features.signal_decomposition import emd_decompose
        er = emd_decompose(signal, sample_rate_hz)
        ep = emd_band_powers(er)
        stats["imf_powers"] = ep
        stats["dominant_imf"] = dominant_imf_band(ep)
        stats["imf_mean_freqs"] = [imf.mean_freq for imf in er.imfs]
        fig_imfs = plot_imfs(timestamps_s, er)
        fig_power = plot_imf_power_spectrum(er)
        return fig_imfs, fig_power, stats

    else:
        raise ValueError("method must be 'wavelet' or 'emd'")


def dominant_wavelet_band(wp: dict[str, float]) -> str:
    return max(wp, key=wp.get)


def emd_band_powers(er) -> dict[str, float]:
    from features.signal_decomposition import emd_band_powers
    return emd_band_powers(er)


def dominant_imf_band(ep: dict[str, float]) -> str:
    return max(ep, key=ep.get)
