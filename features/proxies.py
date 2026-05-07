"""Proxy importance score and sub-window ranking."""

from dataclasses import dataclass

import numpy as np

from .time_domain import compute_enmo, compute_mad_rolling, compute_mad
from .frequency_domain import spectral_energy_band


@dataclass
class ProxyScoreResult:
    proxy_score: np.ndarray
    enmo: np.ndarray
    mad_series: np.ndarray
    spectral_energy: float
    threshold_90p: float
    high_intensity_mask: np.ndarray
    # Per-component normalized scores
    enmo_norm: np.ndarray
    mad_norm: np.ndarray
    spec_norm_val: float
    # Weighted contributions
    weighted_enmo: np.ndarray
    weighted_mad: np.ndarray
    weighted_spec: float


def compute_proxy_score(
    accel_x: np.ndarray,
    accel_y: np.ndarray,
    accel_z: np.ndarray,
    sample_rate_hz: float,
    weight_enmo: float = 1.0,
    weight_mad: float = 0.5,
    weight_spectral: float = 0.3,
    rolling_window_sec: float = 5.0,
) -> ProxyScoreResult:
    """Compute composite proxy score for activity intensity."""
    enmo = compute_enmo(accel_x, accel_y, accel_z)

    # Use ENMO as base signal for MAD and spectral
    window_samples = max(1, int(rolling_window_sec * sample_rate_hz))
    mad_series = compute_mad_rolling(enmo, window_samples)
    mad_val = compute_mad(enmo)

    # Fill NaN edges of MAD series with overall MAD
    nan_mask = np.isnan(mad_series)
    mad_series[nan_mask] = mad_val

    spec_energy = spectral_energy_band(enmo, sample_rate_hz, 1.0, 3.0)

    # Normalize components to comparable scales
    enmo_norm = enmo / (np.max(enmo) + 1e-8)
    mad_norm = mad_series / (np.max(mad_series) + 1e-8)
    spec_norm = spec_energy / (spec_energy + 1e-8)

    proxy = weight_enmo * enmo_norm + weight_mad * mad_norm + weight_spectral * spec_norm

    threshold_90p = float(np.percentile(proxy, 90))
    high_mask = proxy >= threshold_90p

    return ProxyScoreResult(
        proxy_score=proxy,
        enmo=enmo,
        mad_series=mad_series,
        spectral_energy=spec_energy,
        threshold_90p=threshold_90p,
        high_intensity_mask=high_mask,
        enmo_norm=enmo_norm,
        mad_norm=mad_norm,
        spec_norm_val=spec_norm,
        weighted_enmo=weight_enmo * enmo_norm,
        weighted_mad=weight_mad * mad_norm,
        weighted_spec=weight_spectral * spec_norm,
    )


@dataclass
class SubWindow:
    start_idx: int
    end_idx: int
    mean_score: float


def rank_sub_windows(
    proxy_score: np.ndarray,
    sample_rate_hz: float,
    sub_window_sec: float = 15.0,
    top_k: int = 5,
) -> list[SubWindow]:
    """Rank sub-windows by mean proxy score. Return top-K."""
    n_samples = max(1, int(sub_window_sec * sample_rate_hz))
    n_subs = len(proxy_score) // n_samples

    if n_subs == 0:
        return [SubWindow(0, len(proxy_score), float(np.mean(proxy_score)))]

    subs = []
    for i in range(n_subs):
        start = i * n_samples
        end = start + n_samples
        mean_score = float(np.mean(proxy_score[start:end]))
        subs.append(SubWindow(start, end, mean_score))

    # Handle remainder
    remainder_start = n_subs * n_samples
    if remainder_start < len(proxy_score):
        subs.append(
            SubWindow(
                remainder_start,
                len(proxy_score),
                float(np.mean(proxy_score[remainder_start:])),
            )
        )

    subs.sort(key=lambda s: s.mean_score, reverse=True)
    return subs[:top_k]
