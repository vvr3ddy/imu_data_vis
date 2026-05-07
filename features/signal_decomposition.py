"""Signal decomposition techniques for IMU time-series analysis."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pywt
from PyEMD import EMD


# ─────────────────────────────────────────────────────────────────────────────
# Data containers
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class WaveletComponents:
    """Discrete Wavelet Transform (DWT) decomposition."""
    coeffs: list  # [cA_n, cD_n, ..., cD_1] from pywt.wavedec
    wavelengths_hz: list[float]  # Approximate frequency band centers
    reconstructed: dict[str, np.ndarray]  # label -> signal reconstruction
    wavelet: str
    level: int


@dataclass
class IMFResult:
    """Single Intrinsic Mode Function from EMD."""
    imf: np.ndarray
    instantaneous_freq: np.ndarray  # Hz
    instantaneous_amp: np.ndarray
    mean_freq: float
    std_freq: float
    total_power: float


@dataclass
class EMDResult:
    """Empirical Mode Decomposition result."""
    imfs: list[IMFResult]
    residual: np.ndarray
    sample_rate_hz: float


class PrincipalBand(NamedTuple):
    """Identified principal frequency band."""
    band_label: str
    f_low: float
    f_high: float
    power: float
    dominant_component: str  # 'wavelet' or 'imf'
    component_index: int


# ─────────────────────────────────────────────────────────────────────────────
# Wavelet decomposition
# ─────────────────────────────────────────────────────────────────────────────
def wavelet_decompose(
    signal: np.ndarray,
    sample_rate_hz: float,
    wavelet: str = "db4",
    max_level: int | None = None,
) -> WaveletComponents:
    """
    Decompose signal using Discrete Wavelet Transform (DWT).

    Returns WaveletComponents with reconstructed signals for each frequency band.
    """
    if max_level is None:
        max_level = pywt.dwt_max_level(len(signal), pywt.Wavelet(wavelet).dec_len)
    max_level = min(max_level, 5)  # cap levels to avoid over-decomposition

    # Multi-level decomposition
    coeffs = pywt.wavedec(signal, wavelet, level=max_level)

    # Reconstruct each sub-band
    reconstructed = {}
    wavelengths = []

    # Approximation (low-frequency band)
    approx = coeffs[0]
    approx_freq_center = sample_rate_hz / (2 ** (max_level + 1))
    wavelengths.append(approx_freq_center)
    reconstructed["approx"] = pywt.upcoef("a", approx, wavelet, level=max_level, take=len(signal))

    # Details (high-frequency bands, reversed order: Dmax … D1)
    for i, cD in enumerate(reversed(coeffs[1:])):
        level = max_level - i
        f_center = sample_rate_hz / (2 ** (level + 1))
        wavelengths.append(f_center)
        label = f"detail_{level}"
        reconstructed[label] = pywt.upcoef("d", cD, wavelet, level=level, take=len(signal))

    return WaveletComponents(
        coeffs=coeffs,
        wavelengths_hz=wavelengths,
        reconstructed=reconstructed,
        wavelet=wavelet,
        level=max_level,
    )


def wavelet_band_powers(
    signal: np.ndarray,
    sample_rate_hz: float,
    wavelet: str = "db4",
    max_level: int | None = None,
) -> dict[str, float]:
    """
    Compute power in each wavelet sub-band.
    Returns dict: {'approx': power, 'detail_5': power, ...}
    """
    comps = wavelet_decompose(signal, sample_rate_hz, wavelet, max_level)
    powers = {}
    for label, recon in comps.reconstructed.items():
        # Power = variance (energy) of the reconstructed component
        powers[label] = float(np.var(recon))
    return powers


def dominant_wavelet_band(wavelet_powers: dict[str, float]) -> str:
    """Return the label of the band with highest power."""
    return max(wavelet_powers, key=wavelet_powers.get)


def wavelet_band_freq_ranges(
    sample_rate_hz: float, max_level: int
) -> dict[str, tuple[float, float]]:
    """Map wavelet sub-band labels to (f_low, f_high) Hz."""
    ranges = {}
    # Approximation band: 0 to SR / 2^(max_level)
    ranges["approx"] = (0.0, sample_rate_hz / (2 ** max_level))
    # Detail bands: detail_N covers [SR/2^(N+1), SR/2^N]
    for level in range(max_level, 0, -1):
        f_low = sample_rate_hz / (2 ** (level + 1))
        f_high = sample_rate_hz / (2 ** level)
        ranges[f"detail_{level}"] = (f_low, f_high)
    return ranges


def wavelet_band_labels(
    sample_rate_hz: float, max_level: int
) -> dict[str, str]:
    """Human-readable frequency labels for each wavelet sub-band."""
    ranges = wavelet_band_freq_ranges(sample_rate_hz, max_level)
    return {
        label: f"{label} ({flo:.1f}–{fhi:.1f} Hz)"
        for label, (flo, fhi) in ranges.items()
    }


# ─────────────────────────────────────────────────────────────────────────────
# EMD decomposition
# ─────────────────────────────────────────────────────────────────────────────
def emd_decompose(
    signal: np.ndarray,
    sample_rate_hz: float,
    max_imfs: int = 5,
) -> EMDResult:
    """
    Decompose signal into Intrinsic Mode Functions (IMFs) using EMD.
    Returns IMFs with instantaneous frequency information via Hilbert transform.
    """
    emd = EMD(max_imf=max_imfs)
    imfs = emd.emd(signal, max_imf=max_imfs)

    imf_results = []
    for i in range(imfs.shape[0]):
        imf_signal = imfs[i, :]

        # Hilbert transform to get instantaneous frequency
        from scipy.signal import hilbert
        analytic = hilbert(imf_signal)
        inst_phase = np.unwrap(np.angle(analytic))
        inst_freq = np.diff(inst_phase) * sample_rate_hz / (2 * np.pi)
        inst_freq = np.concatenate([[inst_freq[0]], inst_freq])  # pad

        # Instantaneous amplitude
        inst_amp = np.abs(analytic)

        imf_results.append(
            IMFResult(
                imf=imf_signal,
                instantaneous_freq=inst_freq,
                instantaneous_amp=inst_amp,
                mean_freq=float(np.mean(inst_freq)),
                std_freq=float(np.std(inst_freq)),
                total_power=float(np.var(imf_signal)),
            )
        )

    residual = signal - np.sum(imfs, axis=0)
    return EMDResult(
        imfs=imf_results,
        residual=residual,
        sample_rate_hz=sample_rate_hz,
    )


def emd_band_powers(emd_result: EMDResult) -> dict[str, float]:
    """
    Compute power in each IMF.
    Returns dict: {'imf_0': power, 'imf_1': power, ...}
    """
    powers = {}
    for idx, imf in enumerate(emd_result.imfs):
        powers[f"imf_{idx}"] = imf.total_power
    return powers


def dominant_imf_band(emd_powers: dict[str, float]) -> str:
    """Return IMF label with highest power."""
    return max(emd_powers, key=emd_powers.get)


# ─────────────────────────────────────────────────────────────────────────────
# Principal frequency band identification (combined)
# ─────────────────────────────────────────────────────────────────────────────
def identify_principal_band(
    signal: np.ndarray,
    sample_rate_hz: float,
    method: str = "wavelet",
    max_freq_hz: float = 20.0,
) -> PrincipalBand:
    """
    Identify the principal frequency band using the specified decomposition method.

    Parameters
    ----------
    signal : np.ndarray
        Input time-series (e.g., ENMO, accelerometer axis)
    sample_rate_hz : float
        Sampling frequency
    method : str
        'wavelet' or 'emd'
    max_freq_hz : float
        Maximum physiologically relevant frequency. Bands entirely above
        this threshold are excluded from principal band selection.
        Default 20 Hz (human IMU motion range).

    Returns
    -------
    PrincipalBand
        Identified band with label, bounds, and power
    """
    if method == "wavelet":
        wp = wavelet_band_powers(signal, sample_rate_hz)
        comps = wavelet_decompose(signal, sample_rate_hz)
        freq_ranges = wavelet_band_freq_ranges(sample_rate_hz, comps.level)

        # Filter to physiologically relevant bands
        relevant_wp = {
            label: pwr for label, pwr in wp.items()
            if label in freq_ranges and freq_ranges[label][1] <= max_freq_hz
        }

        if not relevant_wp:
            # Fallback: pick lowest-frequency band available
            relevant_wp = wp

        label = max(relevant_wp, key=relevant_wp.get)
        power = wp[label]
        f_low, f_high = freq_ranges.get(label, (0.0, 0.0))

        return PrincipalBand(
            band_label=f"{f_low:.2f}–{f_high:.2f} Hz",
            f_low=f_low,
            f_high=f_high,
            power=power,
            dominant_component="wavelet",
            component_index=int(label.split("_")[1]) if "_" in label else -1,
        )

    elif method == "emd":
        er = emd_decompose(signal, sample_rate_hz)
        ep = emd_band_powers(er)

        # Filter IMFs to physiologically relevant range
        relevant_ep = {
            label: pwr for label, pwr in ep.items()
            if er.imfs[int(label.split("_")[1])].mean_freq <= max_freq_hz
        }
        if not relevant_ep:
            relevant_ep = ep

        label = max(relevant_ep, key=relevant_ep.get)
        idx = int(label.split("_")[1])
        imf = er.imfs[idx]

        f_center = imf.mean_freq
        f_span = max(imf.std_freq, 0.5)
        f_low = max(0, f_center - f_span)
        f_high = f_center + f_span

        return PrincipalBand(
            band_label=f"{f_low:.2f}–{f_high:.2f} Hz",
            f_low=f_low,
            f_high=f_high,
            power=ep[label],
            dominant_component="emd",
            component_index=idx,
        )

    else:
        raise ValueError(f"Unknown method: {method}. Use 'wavelet' or 'emd'.")


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────
def recommend_wavelet(sample_rate_hz: float) -> str:
    """Suggest a wavelet based on sampling rate."""
    if sample_rate_hz >= 100:
        return "db4"  # good for high sample rates
    else:
        return "db2"  # simpler wavelet for lower rates


def decompose_summary(
    signal: np.ndarray,
    sample_rate_hz: float,
    method: str = "wavelet",
) -> dict:
    """
    Return a dict with decomposition summary statistics.
    Used by the dashboard panel.
    """
    result = {
        "method": method,
        "sample_rate_hz": sample_rate_hz,
        "signal_length": len(signal),
        "signal_duration_s": len(signal) / sample_rate_hz,
    }

    if method == "wavelet":
        wp = wavelet_band_powers(signal, sample_rate_hz)
        result["bands"] = wp
        result["dominant_band"] = dominant_wavelet_band(wp)
    elif method == "emd":
        er = emd_decompose(signal, sample_rate_hz)
        ep = emd_band_powers(er)
        result["imf_powers"] = ep
        result["dominant_imf"] = dominant_imf_band(ep)
        result["imf_mean_freqs"] = [imf.mean_freq for imf in er.imfs]

    return result
