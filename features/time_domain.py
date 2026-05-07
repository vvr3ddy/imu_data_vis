"""Time-domain feature computation for IMU windows."""

from dataclasses import dataclass

import numpy as np


@dataclass
class MagnitudeFeatures:
    enmo: np.ndarray
    vector_magnitude: np.ndarray
    enmo_mean: float
    enmo_std: float
    vm_mean: float
    vm_std: float


def compute_vector_magnitude(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.sqrt(x**2 + y**2 + z**2)


def compute_enmo(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Euclidean Norm Minus One. Clipped at zero."""
    vm = compute_vector_magnitude(x, y, z)
    return np.clip(vm - 1.0, 0.0, None)


def compute_magnitude_features(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> MagnitudeFeatures:
    vm = compute_vector_magnitude(x, y, z)
    enmo = np.clip(vm - 1.0, 0.0, None)
    return MagnitudeFeatures(
        enmo=enmo,
        vector_magnitude=vm,
        enmo_mean=float(np.mean(enmo)),
        enmo_std=float(np.std(enmo)),
        vm_mean=float(np.mean(vm)),
        vm_std=float(np.std(vm)),
    )


@dataclass
class VariabilityFeatures:
    rolling_std: np.ndarray
    mad: float
    mad_series: np.ndarray | None


def compute_rolling_std(
    signal: np.ndarray, window_samples: int
) -> np.ndarray:
    """Rolling standard deviation with nan-padding at edges."""
    if len(signal) < window_samples:
        return np.full(len(signal), np.nan)

    cumsum = np.cumsum(signal)
    cumsum2 = np.cumsum(signal**2)
    # Shift to get window sums
    def _win_sum(cs: np.ndarray) -> np.ndarray:
        padded = np.empty(len(cs) + 1)
        padded[0] = 0.0
        padded[1:] = cs
        return padded[window_samples:] - padded[:-window_samples]

    n = len(signal) - window_samples + 1
    w_sum = _win_sum(cumsum)[:n]
    w_sum2 = _win_sum(cumsum2)[:n]
    mean = w_sum / window_samples
    var = (w_sum2 / window_samples) - mean**2
    var = np.clip(var, 0.0, None)
    std = np.sqrt(var)

    # Pad front
    pad = np.full(window_samples - 1, np.nan)
    return np.concatenate([pad, std])


def compute_mad(signal: np.ndarray) -> float:
    """Mean Amplitude Deviation: mean(|signal - mean(signal)|)."""
    return float(np.mean(np.abs(signal - np.mean(signal))))


def compute_mad_rolling(
    signal: np.ndarray, window_samples: int
) -> np.ndarray:
    """Rolling MAD: mean(|x_i - mean(x_window)|) per window."""
    if len(signal) < window_samples:
        return np.full(len(signal), np.nan)

    n = len(signal) - window_samples + 1
    result = np.empty(n)
    for i in range(n):
        w = signal[i : i + window_samples]
        result[i] = np.mean(np.abs(w - np.mean(w)))

    pad = np.full(window_samples - 1, np.nan)
    return np.concatenate([pad, result])


def compute_variability_features(
    signal: np.ndarray,
    sample_rate_hz: float,
    rolling_window_sec: float = 10.0,
) -> VariabilityFeatures:
    window_samples = max(1, int(rolling_window_sec * sample_rate_hz))
    rolling_std = compute_rolling_std(signal, window_samples)
    mad = compute_mad(signal)
    mad_series = compute_mad_rolling(signal, window_samples)
    return VariabilityFeatures(
        rolling_std=rolling_std,
        mad=mad,
        mad_series=mad_series,
    )
