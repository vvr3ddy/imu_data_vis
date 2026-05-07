"""Actigraphy and circadian rhythm metrics for IMU data."""

from dataclasses import dataclass

import numpy as np


@dataclass
class ZAngleResult:
    z_angle: np.ndarray          # degrees
    z_angle_mean: float
    z_angle_std: float
    upright_pct: float           # % samples above posture threshold


def compute_z_angle(
    ax: np.ndarray,
    ay: np.ndarray,
    az: np.ndarray,
    upright_threshold_deg: float = 30.0,
) -> ZAngleResult:
    """Compute z-angle w.r.t. x-y plane in degrees.

    z_angle = arctan2(az, sqrt(ax² + ay²))
    0° = device lying flat, 90° = device vertical.
    """
    horiz = np.sqrt(ax**2 + ay**2)
    z_angle = np.degrees(np.arctan2(az, horiz))
    upright_pct = float(np.mean(z_angle > upright_threshold_deg) * 100.0)
    return ZAngleResult(
        z_angle=z_angle,
        z_angle_mean=float(np.mean(z_angle)),
        z_angle_std=float(np.std(z_angle)),
        upright_pct=upright_pct,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Epoch binning
# ─────────────────────────────────────────────────────────────────────────────

def compute_epoch_means(
    signal: np.ndarray,
    sample_rate_hz: float,
    epoch_sec: float = 60.0,
) -> np.ndarray:
    """Bin signal into non-overlapping epochs, return mean per epoch."""
    epoch_samples = max(1, int(epoch_sec * sample_rate_hz))
    n_epochs = len(signal) // epoch_samples
    if n_epochs == 0:
        return np.array([float(np.mean(signal))])
    trimmed = signal[: n_epochs * epoch_samples]
    return trimmed.reshape(n_epochs, epoch_samples).mean(axis=1)


def epoch_to_hourly(epoch_means: np.ndarray, epoch_sec: float = 60.0) -> np.ndarray:
    """Aggregate epoch means into hourly bins."""
    epochs_per_hour = max(1, int(3600.0 / epoch_sec))
    n_hours = len(epoch_means) // epochs_per_hour
    if n_hours == 0:
        return np.array([float(np.mean(epoch_means))])
    trimmed = epoch_means[: n_hours * epochs_per_hour]
    return trimmed.reshape(n_hours, epochs_per_hour).mean(axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# M10 / L5 / RA
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class M10L5Result:
    M10: float                    # mean of most active M epochs
    L5: float                     # mean of least active L epochs
    RA: float                     # relative amplitude
    M10_start_hour: int           # epoch index where M window starts
    L5_start_hour: int            # epoch index where L window starts
    hourly_activity: np.ndarray   # per-epoch means for plotting
    actual_m_hours: float         # actual M window size (may be scaled down)
    actual_l_hours: float         # actual L window size (may be scaled down)


def compute_m10_l5(
    enmo: np.ndarray,
    sample_rate_hz: float,
    epoch_sec: float = 60.0,
    m10_hours: int = 10,
    l5_hours: int = 5,
) -> M10L5Result:
    """Compute M10, L5, and Relative Amplitude from ENMO signal.

    Automatically scales M/L window sizes when data duration is shorter
    than the requested window sizes.
    """
    epoch_means = compute_epoch_means(enmo, sample_rate_hz, epoch_sec)
    n = len(epoch_means)

    # Scale M/L to available data: M uses top 10/24 of data, L uses bottom 5/24
    m_epochs = max(1, int(m10_hours / 24.0 * n))
    l_epochs = max(1, int(l5_hours / 24.0 * n))
    # Ensure they don't overlap entirely
    m_epochs = min(m_epochs, n)
    l_epochs = min(l_epochs, n - m_epochs + 1) if n > m_epochs else 1
    l_epochs = max(1, l_epochs)

    # M: rolling mean over m_epochs, pick max
    best_m = -np.inf
    m_start = 0
    for i in range(n - m_epochs + 1):
        val = float(np.mean(epoch_means[i : i + m_epochs]))
        if val > best_m:
            best_m = val
            m_start = i

    # L: rolling mean over l_epochs, pick min
    best_l = np.inf
    l_start = 0
    for i in range(n - l_epochs + 1):
        val = float(np.mean(epoch_means[i : i + l_epochs]))
        if val < best_l:
            best_l = val
            l_start = i

    ra = (best_m - best_l) / (best_m + best_l + 1e-12)

    actual_m_hrs = m_epochs * epoch_sec / 3600.0
    actual_l_hrs = l_epochs * epoch_sec / 3600.0

    return M10L5Result(
        M10=best_m,
        L5=best_l,
        RA=ra,
        M10_start_hour=m_start,
        L5_start_hour=l_start,
        hourly_activity=epoch_means,
        actual_m_hours=actual_m_hrs,
        actual_l_hours=actual_l_hrs,
    )


# ─────────────────────────────────────────────────────────────────────────────
# IV (Intradaily Variability)
# ─────────────────────────────────────────────────────────────────────────────

def compute_iv(hourly_activity: np.ndarray) -> float:
    """Intradaily Variability: fragmentation of rest-activity pattern.

    IV = N * sum((x_i - x_{i-1})²) / ((N-1) * sum((x_i - x_mean)²))

    Typical range: 0.5–2.0 for human activity. Higher = more fragmented.
    """
    n = len(hourly_activity)
    if n < 2:
        return 0.0
    mean_val = np.mean(hourly_activity)
    numerator = np.sum(np.diff(hourly_activity) ** 2)
    denominator = np.sum((hourly_activity - mean_val) ** 2)
    if denominator < 1e-12:
        return 0.0
    return float(n * numerator / ((n - 1) * denominator))


# ─────────────────────────────────────────────────────────────────────────────
# IS (Interdaily Stability)
# ─────────────────────────────────────────────────────────────────────────────

def compute_is(hourly_by_day: list[np.ndarray]) -> float:
    """Interdaily Stability: alignment to 24h cycle across days.

    IS = N * sum((x_h - x_total_mean)²) / (H * sum((x_i - x_total_mean)²))

    Requires hourly activity arrays from multiple days (same hour index).
    Higher IS = more stable circadian rhythm.
    """
    if len(hourly_by_day) < 2:
        return 0.0

    # Align to same length (use min hours across days)
    min_h = min(len(h) for h in hourly_by_day)
    aligned = np.array([h[:min_h] for h in hourly_by_day])  # (days, hours)

    total_vals = aligned.flatten()
    n = len(total_vals)
    h = min_h

    hour_means = aligned.mean(axis=0)       # mean per hour across days
    total_mean = float(np.mean(total_vals))

    numerator = np.sum((hour_means - total_mean) ** 2)
    denominator = np.sum((total_vals - total_mean) ** 2)

    if denominator < 1e-12:
        return 0.0
    return float(n * numerator / (h * denominator))


# ─────────────────────────────────────────────────────────────────────────────
# Combined circadian metrics
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CircadianResult:
    IV: float
    IS: float
    m10l5: M10L5Result
