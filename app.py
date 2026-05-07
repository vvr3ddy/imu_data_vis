"""IMU Data Explorer — Streamlit dashboard for exploratory time-series analysis."""

import streamlit as st
from streamlit import session_state as ss

from datetime import datetime, timezone

import numpy as np
import polars as pl

from data_loader import (
    load_lazy_frame,
    get_columns,
    validate_numeric_column,
    parse_timestamp_column,
    detect_days,
    collect_day,
)
from windowing import compute_day_windows, slice_window, window_to_numpy, window_timestamps_s
from preprocessing import remove_nulls, estimate_sample_rate_hz
from features.time_domain import compute_magnitude_features, compute_variability_features
from features.frequency_domain import compute_frequency_features
from features.proxies import compute_proxy_score, rank_sub_windows
from features.signal_decomposition import decompose_summary, identify_principal_band, wavelet_decompose, emd_decompose
from plotting.time_series import plot_imu_signals, plot_enmo_timeseries
from plotting.feature_plots import (
    plot_enmo_histogram,
    plot_rolling_variance,
    plot_mad_distribution,
    plot_psd,
    plot_band_power,
    plot_proxy_timeseries,
    plot_proxy_histogram,
    plot_sub_window_ranking,
)
from plotting.decomposition_plots import (
    plot_wavelet_bands,
    plot_wavelet_power_spectrum,
    plot_imfs,
    plot_imf_instantaneous_frequency,
    plot_imf_power_spectrum,
)
from state.session_state import (
    init_defaults,
    reset_on_new_file,
    reset_on_day_change,
    reset_on_window_size_change,
    reset_on_ts_change,
)

st.set_page_config(page_title="IMU Explorer", layout="wide")
init_defaults()

# ── Sidebar ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("IMU Explorer")

    uploaded = st.file_uploader(
        "Upload IMU data",
        type=["csv", "gz"],
        accept_multiple_files=False,
    )

    if uploaded and (ss.lf is None or ss.filename != uploaded.name):
        raw = uploaded.read()
        ss.lf = load_lazy_frame(raw, uploaded.name)
        ss.filename = uploaded.name
        ss.columns = get_columns(ss.lf)
        reset_on_new_file()

    if ss.lf is not None:
        st.divider()

        # Timestamp column
        # Determine current index safely
        default_ts_idx = 0
        if ss.ts_col in ss.columns:
            default_ts_idx = ss.columns.index(ss.ts_col)
        ts_col = st.selectbox("Timestamp column", ss.columns, index=default_ts_idx)
        if ts_col != ss.ts_col:
            try:
                # Attempt to parse the selected column as timestamp
                new_lf = parse_timestamp_column(ss.lf, ts_col)
                # Validate: ensure column is Datetime after parsing
                schema = new_lf.collect_schema()
                if schema[ts_col] != pl.Datetime:
                    raise ValueError(f"Column '{ts_col}' is not a valid datetime (got {schema[ts_col]}). Select a proper timestamp column.")
                # Success: update state and clear derived caches
                ss.ts_col = ts_col
                ss.lf = new_lf
                reset_on_ts_change()
            except Exception as e:
                st.error(f"Cannot use '{ts_col}' as timestamp: {e}")

        # Sensor columns
        remaining = [c for c in ss.columns if c != ss.ts_col]
        accel_cols = st.multiselect("Accelerometer columns (x, y, z)", remaining)
        gyro_cols = st.multiselect(
            "Gyroscope columns (x, y, z)",
            [c for c in remaining if c not in accel_cols],
        )

        ss.accel_cols = accel_cols
        ss.gyro_cols = gyro_cols

        # Validate numeric
        all_sensor = accel_cols + gyro_cols
        bad = [c for c in all_sensor if not validate_numeric_column(ss.lf, c)]
        if bad:
            st.error(f"Non-numeric columns: {bad}")

        # Day detection
        if ss.ts_col and not ss.dates:
            dates, day_meta = detect_days(ss.lf, ss.ts_col)
            ss.dates = dates
            ss.day_meta = day_meta

        if ss.dates:
            st.divider()
            selected = st.selectbox(
                "Select Day to Explore",
                ss.dates,
                index=0 if ss.selected_date is None else ss.dates.index(ss.selected_date) if ss.selected_date in ss.dates else 0,
            )
            if selected != ss.selected_date:
                ss.selected_date = selected
                reset_on_day_change()

            # Window size slider
            win_min = st.slider("Window size (min)", 5, 60, 15, step=1)
            win_val = float(win_min)
            if win_val != ss.window_minutes:
                ss.window_minutes = win_val
                reset_on_window_size_change()

# ── Main Content ─────────────────────────────────────────────────────────
if ss.lf is None:
    st.info("Upload a CSV or CSV.GZ file to begin.")
    st.stop()

if not ss.dates or ss.selected_date is None:
    st.info("Configure columns in the sidebar, then select a day.")
    st.stop()

# Collect selected day
if not ss.day_loaded:
    ss.day_df = collect_day(ss.lf, ss.ts_col, ss.selected_date)
    sensor_cols = ss.accel_cols + ss.gyro_cols
    if sensor_cols:
        ss.day_df = remove_nulls(ss.day_df, sensor_cols)
    ss.sample_rate_hz = estimate_sample_rate_hz(ss.day_df[ss.ts_col])
    ss.day_loaded = True

if ss.sample_rate_hz > 0:
    st.caption(f"Sample rate: ~{ss.sample_rate_hz:.1f} Hz | Rows: {len(ss.day_df):,}")

# Window bounds
if not ss.windows:
    ss.windows = compute_day_windows(ss.day_df, ss.ts_col, ss.window_minutes)

if not ss.windows:
    st.warning("No data windows found for this day.")
    st.stop()

# Clamp window index
ss.window_idx = max(0, min(ss.window_idx, len(ss.windows) - 1))

# Navigation
col_nav1, col_nav2, col_nav3, col_info = st.columns([1, 1, 1, 3])
with col_nav1:
    if st.button("⬅ Previous") and ss.window_idx > 0:
        ss.window_idx -= 1
with col_nav2:
    if st.button("➡ Next") and ss.window_idx < len(ss.windows) - 1:
        ss.window_idx += 1
with col_nav3:
    st.markdown(f"**Window {ss.window_idx + 1} / {len(ss.windows)}**")

bounds = ss.windows[ss.window_idx]
t_start = datetime.fromtimestamp(bounds.start_ns / 1e9, tz=timezone.utc)
t_end = datetime.fromtimestamp(bounds.end_ns / 1e9, tz=timezone.utc)
with col_info:
    st.caption(f"{t_start} → {t_end}")

# Slice window
wdf = slice_window(ss.day_df, ss.ts_col, bounds)
if len(wdf) == 0:
    st.warning("Empty window. Try a different window or day.")
    st.stop()

# ── Two-Column Signal Plot ──────────────────────────────────────────────
accel_fig, gyro_fig = plot_imu_signals(wdf, ss.ts_col, ss.accel_cols, ss.gyro_cols)

left_col, right_col = st.columns(2)
with left_col:
    if accel_fig:
        st.plotly_chart(accel_fig, use_container_width=True)
    else:
        st.info("Select accelerometer columns in sidebar.")
with right_col:
    if gyro_fig:
        st.plotly_chart(gyro_fig, use_container_width=True)
    else:
        st.info("Select gyroscope columns in sidebar.")

# ── Feature Exploration Panel ───────────────────────────────────────────
st.divider()

if not ss.accel_cols:
    st.info("Select accelerometer columns to enable feature exploration.")
    st.stop()

data = window_to_numpy(wdf, ss.accel_cols)
ax, ay, az = data[ss.accel_cols[0]], data[ss.accel_cols[1]], data[ss.accel_cols[2]]
ts_s = window_timestamps_s(wdf, ss.ts_col)
sr = ss.sample_rate_hz if ss.sample_rate_hz > 0 else 50.0

# (a) Signal Magnitude
with st.expander("Signal Magnitude Features (ENMO)", expanded=True):
    mag = compute_magnitude_features(ax, ay, az)
    c1, c2 = st.columns(2)
    with c1:
        st.metric("ENMO Mean", f"{mag.enmo_mean:.4f}")
        st.metric("ENMO Std", f"{mag.enmo_std:.4f}")
        fig_enmo_ts = plot_enmo_timeseries(ts_s, mag.enmo)
        st.plotly_chart(fig_enmo_ts, use_container_width=True)
    with c2:
        st.metric("VM Mean", f"{mag.vm_mean:.4f}")
        st.metric("VM Std", f"{mag.vm_std:.4f}")
        st.plotly_chart(plot_enmo_histogram(mag.enmo), use_container_width=True)

# (b) Variability
with st.expander("Variability Features (Rolling Std, MAD)"):
    rolling_sec = st.slider("Rolling window (sec)", 5, 30, 10, step=1, key="rolling_sec")
    var_feats = compute_variability_features(mag.enmo, sr, rolling_sec)
    c1, c2 = st.columns(2)
    with c1:
        st.metric("MAD", f"{var_feats.mad:.4f}")
        st.plotly_chart(plot_rolling_variance(ts_s, var_feats.rolling_std), use_container_width=True)
    with c2:
        if var_feats.mad_series is not None:
            st.plotly_chart(plot_mad_distribution(var_feats.mad_series), use_container_width=True)

# (c) Frequency Domain
with st.expander("Frequency Domain (PSD, Band Power)"):
    freq_feats = compute_frequency_features(mag.enmo, sr)
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Dominant Freq", f"{freq_feats.dominant_freq:.2f} Hz")
        st.plotly_chart(plot_psd(freq_feats.freqs, freq_feats.psd), use_container_width=True)
    with c2:
        for band, pwr in freq_feats.band_power.items():
            st.metric(band, f"{pwr:.4e} g²")
        st.plotly_chart(plot_band_power(freq_feats.band_power), use_container_width=True)

# (d) Signal Decomposition
with st.expander("Signal Decomposition (Principal Band)", expanded=False):
    dec_method = st.selectbox(
        "Decomposition method",
        ["wavelet", "emd"],
        format_func=lambda x: "Wavelet DWT" if x == "wavelet" else "EMD (Hilbert-Huang)",
        key="dec_method",
    )

    # Decompose ENMO signal
    sig = mag.enmo

    # Compute decomposition summary and principal band
    decomp = decompose_summary(sig, sr, method=dec_method)
    principal = identify_principal_band(sig, sr, method=dec_method)

    st.markdown("#### Principal Frequency Band")
    pc1, pc2, pc3 = st.columns(3)
    with pc1:
        st.metric("Band", principal.band_label)
    with pc2:
        st.metric("Power", f"{principal.power:.4e}")
    with pc3:
        st.metric("Component", f"{principal.dominant_component.upper()} {principal.component_index + 1 if principal.component_index >= 0 else 'N/A'}")

    if dec_method == "wavelet":
        comps = wavelet_decompose(sig, sr)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_wavelet_bands(ts_s, comps), use_container_width=True)
        with c2:
            st.plotly_chart(plot_wavelet_power_spectrum(decomp["bands"]), use_container_width=True)
    else:
        emd_res = emd_decompose(sig, sr)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_imfs(ts_s, emd_res), use_container_width=True)
        with c2:
            st.plotly_chart(plot_imf_power_spectrum(emd_res), use_container_width=True)
        st.plotly_chart(plot_imf_instantaneous_frequency(ts_s, emd_res), use_container_width=True)

# (e) Proxy Score
with st.expander("Proxy Importance Score"):
    c1, c2, c3 = st.columns(3)
    with c1:
        w_enmo = st.number_input("Weight ENMO", value=1.0, step=0.1, key="w_enmo")
    with c2:
        w_mad = st.number_input("Weight MAD", value=0.5, step=0.1, key="w_mad")
    with c3:
        w_spec = st.number_input("Weight Spectral", value=0.3, step=0.1, key="w_spec")

    proxy = compute_proxy_score(ax, ay, az, sr, w_enmo, w_mad, w_spec)

    # Component breakdown
    mean_enmo = float(np.mean(proxy.enmo_norm))
    mean_mad = float(np.mean(proxy.mad_norm))
    st.markdown("#### Component Breakdown")
    bc1, bc2, bc3, bc4 = st.columns(4)
    with bc1:
        st.metric("ENMO (norm)", f"{mean_enmo:.4f}", f"w×score = {w_enmo:.1f} × {mean_enmo:.4f} = {float(np.mean(proxy.weighted_enmo)):.4f}")
    with bc2:
        st.metric("MAD (norm)", f"{mean_mad:.4f}", f"w×score = {w_mad:.1f} × {mean_mad:.4f} = {float(np.mean(proxy.weighted_mad)):.4f}")
    with bc3:
        st.metric("Spectral (norm)", f"{proxy.spec_norm_val:.4f}", f"w×score = {w_spec:.1f} × {proxy.spec_norm_val:.4f} = {proxy.weighted_spec:.4f}")
    with bc4:
        mean_proxy = float(np.mean(proxy.proxy_score))
        st.metric("Proxy (mean)", f"{mean_proxy:.4f}", f"= {float(np.mean(proxy.weighted_enmo)):.4f} + {float(np.mean(proxy.weighted_mad)):.4f} + {proxy.weighted_spec:.4f}")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_proxy_timeseries(ts_s, proxy), use_container_width=True)
    with c2:
        st.plotly_chart(plot_proxy_histogram(proxy.proxy_score), use_container_width=True)
    st.caption(f"90th percentile threshold: {proxy.threshold_90p:.4f} | High-intensity samples: {proxy.high_intensity_mask.sum():,}")

# (e) Sub-Window Ranking
with st.expander("Sub-Window Mini Analysis"):
    sub_sec = st.slider("Sub-window size (sec)", 10, 30, 15, step=5, key="sub_sec")
    top_k = st.slider("Top-K", 3, 10, 5, step=1, key="top_k")
    subs = rank_sub_windows(proxy.proxy_score, sr, sub_sec, top_k)
    if subs:
        for i, s in enumerate(subs):
            st.write(f"#{i+1}: {s.start_idx/sr:.1f}–{s.end_idx/sr:.1f}s — score: {s.mean_score:.4f}")
        st.plotly_chart(plot_sub_window_ranking(subs, sr), use_container_width=True)
