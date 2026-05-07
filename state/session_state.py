"""Centralized Streamlit session state management."""

import streamlit as st


def init_defaults() -> None:
    defaults = {
        "lf": None,
        "filename": None,
        "columns": [],
        "ts_col": None,
        "accel_cols": [],
        "gyro_cols": [],
        "day_df": None,
        "selected_date": None,
        "dates": [],
        "day_meta": None,
        "window_minutes": 15.0,
        "window_idx": 0,
        "windows": [],
        "sample_rate_hz": 0.0,
        "day_loaded": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def reset_on_new_file() -> None:
    """Clear all derived state when a new file is uploaded."""
    for key in [
        "day_df", "selected_date", "dates", "day_meta",
        "window_idx", "windows", "sample_rate_hz", "day_loaded",
    ]:
        st.session_state.pop(key, None)
    init_defaults()


def reset_on_ts_change() -> None:
    """Clear time-dependent derived state when timestamp column changes."""
    for key in ["day_df", "sample_rate_hz", "windows", "day_loaded", "selected_date", "dates", "day_meta"]:
        st.session_state.pop(key, None)
    init_defaults()


def reset_on_day_change() -> None:
    for key in ["window_idx", "windows", "sample_rate_hz", "day_loaded"]:
        st.session_state.pop(key, None)
    init_defaults()


def reset_on_window_size_change() -> None:
    st.session_state["window_idx"] = 0
    st.session_state.pop("windows", None)
    init_defaults()
