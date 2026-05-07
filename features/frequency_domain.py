"""Frequency-domain feature computation using SciPy."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import welch


@dataclass
class FrequencyFeatures:
    freqs: np.ndarray
    psd: np.ndarray
    dominant_freq: float
    band_power: dict[str, float]  # band label -> power


BANDS = {
    "0.1–1 Hz": (0.1, 1.0),
    "1–3 Hz": (1.0, 3.0),
    "3–10 Hz": (3.0, 10.0),
}


def compute_psd(
    signal: np.ndarray,
    sample_rate_hz: float,
    nperseg: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute PSD via Welch's method."""
    if nperseg is None:
        nperseg = min(256, len(signal))
    nperseg = max(16, nperseg)
    if nperseg > len(signal):
        nperseg = len(signal)
    freqs, psd = welch(signal, fs=sample_rate_hz, nperseg=nperseg)
    return freqs, psd


def band_power(
    freqs: np.ndarray, psd: np.ndarray, f_low: float, f_high: float
) -> float:
    """Integrate PSD over a frequency band using trapezoidal rule."""
    mask = (freqs >= f_low) & (freqs <= f_high)
    if mask.sum() < 2:
        return 0.0
    return float(np.trapezoid(psd[mask], freqs[mask]))


def dominant_frequency(freqs: np.ndarray, psd: np.ndarray) -> float:
    """Return frequency with highest PSD value."""
    idx = np.argmax(psd)
    return float(freqs[idx])


def compute_frequency_features(
    signal: np.ndarray,
    sample_rate_hz: float,
) -> FrequencyFeatures:
    freqs, psd = compute_psd(signal, sample_rate_hz)
    dom_freq = dominant_frequency(freqs, psd)
    bp = {}
    for label, (flo, fhi) in BANDS.items():
        bp[label] = band_power(freqs, psd, flo, fhi)
    return FrequencyFeatures(
        freqs=freqs,
        psd=psd,
        dominant_freq=dom_freq,
        band_power=bp,
    )


def spectral_energy_band(
    signal: np.ndarray,
    sample_rate_hz: float,
    f_low: float = 1.0,
    f_high: float = 3.0,
) -> float:
    """Compute spectral energy in a specific band (for proxy score)."""
    freqs, psd = compute_psd(signal, sample_rate_hz)
    return band_power(freqs, psd, f_low, f_high)
