from __future__ import annotations

import pandas as pd
import streamlit as st

from src.feature_extraction import build_feature_table, feature_columns
from src.signal_features import FEATURE_GLOSSARY
from src.visualization import feature_correlation_figure, feature_distribution_figure


def render() -> None:
    st.title("Feature Engineering")
    st.caption("Convert each recording into fixed-length windows and calculate reusable time- and frequency-domain features.")
    records = st.session_state.get("recordings", [])
    if not records:
        st.info("Load recordings in Dataset Explorer first.")
        return
    a, b, c = st.columns(3)
    window_size = a.selectbox("Window size (samples)", [256, 512, 1024, 2048, 4096, 8192], index=3)
    overlap = b.slider("Window overlap", 0.0, 0.9, 0.5, 0.05)
    detrend = c.checkbox("Remove mean before feature extraction", True)
    normalize = st.checkbox("Z-score each recording before segmentation", False)
    if st.button("Extract features", type="primary"):
        try:
            frame = build_feature_table(records, window_size, overlap, detrend, normalize)
            st.session_state["feature_table"] = frame
            st.session_state["feature_settings"] = {"window_size": window_size, "overlap": overlap, "detrend": detrend, "normalize": normalize}
            st.success(f"Extracted {len(frame):,} windows from {len(records)} recording(s).")
        except Exception as exc:
            st.error(str(exc))
    frame = st.session_state.get("feature_table")
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        st.info("Choose the segmentation settings and extract features to inspect the feature matrix.")
        return

    st.subheader("Feature matrix")
    st.caption("Each row is one window. `recording_id` is retained for grouped evaluation and is excluded from model inputs.")
    st.dataframe(frame.head(100), use_container_width=True)
    columns = feature_columns(frame)
    selected_feature = st.selectbox("Feature distribution", columns)
    labelled_frame = frame.dropna(subset=["label"])
    if not labelled_frame.empty:
        st.plotly_chart(feature_distribution_figure(labelled_frame, selected_feature), use_container_width=True)
        corr_cols = st.multiselect("Features for correlation", columns, default=columns[:min(12, len(columns))])
        if len(corr_cols) >= 2:
            st.plotly_chart(feature_correlation_figure(frame, corr_cols), use_container_width=True)
    else:
        st.warning("No labels are assigned. Feature calculation works, but class comparisons and supervised training require labels.")

    st.subheader("Feature glossary")
    glossary_rows = [{"Feature": name, "Meaning": description} for name, description in FEATURE_GLOSSARY.items() if name in columns]
    st.dataframe(pd.DataFrame(glossary_rows), hide_index=True, use_container_width=True)
    st.download_button(
        "Download extracted feature matrix (CSV)",
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name="faultsense_features.csv",
        mime="text/csv",
    )
