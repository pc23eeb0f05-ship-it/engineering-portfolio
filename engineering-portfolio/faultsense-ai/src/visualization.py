from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.signal import spectrogram


def waveform_figure(signal: np.ndarray, sampling_rate: float, title: str = "Vibration waveform", max_points: int = 12000) -> go.Figure:
    x = np.asarray(signal, dtype=float).reshape(-1)
    stride = max(1, int(np.ceil(x.size / max_points)))
    xs = np.arange(0, x.size, stride) / sampling_rate
    fig = go.Figure(go.Scattergl(x=xs, y=x[::stride], mode="lines", name="Amplitude"))
    fig.update_layout(title=title, xaxis_title="Time (s)", yaxis_title="Amplitude", height=360, margin=dict(l=15, r=15, t=45, b=20))
    return fig


def line_figure(x: np.ndarray, y: np.ndarray, title: str, x_title: str, y_title: str) -> go.Figure:
    fig = go.Figure(go.Scattergl(x=x, y=y, mode="lines", name=y_title))
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title=y_title, height=340, margin=dict(l=15, r=15, t=45, b=20))
    return fig


def confusion_figure(matrix: list[list[int]], labels: list[str]) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=matrix, x=labels, y=labels, colorscale="Blues", text=matrix, texttemplate="%{text}", showscale=True))
    fig.update_layout(title="Confusion matrix", xaxis_title="Predicted label", yaxis_title="True label", height=420)
    return fig


def spectrogram_figure(signal: np.ndarray, sampling_rate: float) -> go.Figure:
    f, t, sxx = spectrogram(np.asarray(signal, dtype=float), fs=sampling_rate, nperseg=min(256, len(signal)))
    fig = go.Figure(go.Heatmap(x=t, y=f, z=10 * np.log10(np.maximum(sxx, np.finfo(float).tiny)), colorscale="Viridis", colorbar=dict(title="PSD (dB)")))
    fig.update_layout(title="Spectrogram · Power spectral density", xaxis_title="Time (s)", yaxis_title="Frequency (Hz)", height=420)
    return fig


def feature_correlation_figure(frame: pd.DataFrame, columns: list[str]) -> go.Figure:
    corr = frame[columns].corr(numeric_only=True)
    fig = go.Figure(go.Heatmap(z=corr.to_numpy(), x=corr.columns, y=corr.index, zmin=-1, zmax=1, colorscale="RdBu", colorbar=dict(title="Correlation")))
    fig.update_layout(title="Feature correlation", height=520)
    return fig


def feature_distribution_figure(frame: pd.DataFrame, feature: str) -> go.Figure:
    fig = px.box(frame, x="label", y=feature, color="label", points="outliers", title=f"{feature} by fault category")
    fig.update_layout(showlegend=False, height=380, xaxis_title="Fault category", yaxis_title=feature)
    return fig
