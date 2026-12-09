from __future__ import annotations

import numpy as np
import streamlit as st

from src.preprocessing import preprocess_signal
from src.signal_features import fft_spectrum, signal_summary, welch_psd
from src.visualization import line_figure, spectrogram_figure, waveform_figure


def render() -> None:
    st.title("Signal Analysis")
    records = st.session_state.get("recordings", [])
    if not records:
        st.info("Load recordings in Dataset Explorer first.")
        return
    names = [f"{record.recording_id} · {record.label or 'Unlabelled'} · {record.source_name}" for record in records]
    index = st.selectbox("Recording", range(len(records)), format_func=lambda value: names[value])
    record = records[index]
    left, right = st.columns(2)
    detrend = left.checkbox("Remove signal mean", value=True)
    normalize = right.checkbox("Z-score normalize", value=False)
    try:
        processed = preprocess_signal(record.signal, detrend=detrend, normalize=normalize)
        summary = signal_summary(record.signal, record.sampling_rate)
        frequencies, amplitude = fft_spectrum(processed, record.sampling_rate)
        psd_frequencies, psd = welch_psd(processed, record.sampling_rate)
    except ValueError as exc:
        st.error(str(exc))
        return

    st.subheader("Recording summary")
    metrics = st.columns(5)
    metrics[0].metric("Samples", f"{summary['samples']:,}")
    metrics[1].metric("Duration", f"{summary['duration_s']:.3f} s")
    metrics[2].metric("Sampling rate", f"{record.sampling_rate:,.0f} Hz")
    metrics[3].metric("RMS", f"{summary['rms']:.5g}")
    metrics[4].metric("Sensor", record.sensor)
    st.dataframe({"Statistic": list(summary.keys()), "Value": list(summary.values())}, hide_index=True, use_container_width=True)
    if record.metadata.get("signal_variable"):
        st.caption(f"MATLAB variable: `{record.metadata['signal_variable']}`")
    if record.metadata.get("motor_rpm") is not None:
        st.caption(f"Recorded motor speed metadata: {record.metadata['motor_rpm']:.0f} rpm")
    st.caption(f"Source: {record.source_name} · Provenance: {record.metadata.get('provenance', 'unknown')}")

    st.subheader("Time-domain view")
    st.plotly_chart(waveform_figure(record.signal, record.sampling_rate, "Raw vibration waveform"), use_container_width=True)
    st.plotly_chart(waveform_figure(processed, record.sampling_rate, "Preprocessed vibration waveform"), use_container_width=True)

    st.subheader("Frequency-domain view")
    st.plotly_chart(line_figure(frequencies, amplitude, "Single-sided FFT amplitude spectrum", "Frequency (Hz)", "Amplitude"), use_container_width=True)
    psd_db = 10 * np.log10(np.maximum(psd, np.finfo(float).tiny))
    st.plotly_chart(line_figure(psd_frequencies, psd_db, "Welch power spectral density", "Frequency (Hz)", "PSD (dB re input-amplitude²/Hz)"), use_container_width=True)
    st.caption("The FFT chart shows windowed amplitude. Welch PSD is a spectral density per Hz; it is not the same quantity as the FFT amplitude spectrum.")
    with st.expander("Spectrogram"):
        st.plotly_chart(spectrogram_figure(processed, record.sampling_rate), use_container_width=True)
    st.caption("Preprocessing on this page is exploratory. Model training and inference use the settings stored in each model artifact.")
