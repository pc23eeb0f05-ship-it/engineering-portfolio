from __future__ import annotations

import numpy as np
from scipy import signal as scipy_signal


def preprocess_signal(signal: np.ndarray, detrend: bool = True, normalize: bool = False) -> np.ndarray:
    raw = np.asarray(signal)
    if np.iscomplexobj(raw):
        raise ValueError("Signal must contain real-valued samples, not complex values.")
    x = np.asarray(raw, dtype=float).reshape(-1)
    if x.size < 2:
        raise ValueError("At least two samples are required for preprocessing.")
    if not np.all(np.isfinite(x)):
        raise ValueError("Signal contains missing or non-finite values.")
    if detrend:
        x = scipy_signal.detrend(x, type="constant")
    if normalize:
        std = float(np.std(x))
        tolerance = np.finfo(float).eps * max(1.0, float(np.max(np.abs(x)))) * 16
        if std <= tolerance:
            raise ValueError("Cannot normalize a constant or near-constant signal.")
        x = (x - float(np.mean(x))) / std
    return np.asarray(x, dtype=float)


def segment_signal(signal: np.ndarray, window_size: int = 2048, overlap: float = 0.5) -> list[np.ndarray]:
    raw = np.asarray(signal)
    if np.iscomplexobj(raw):
        raise ValueError("Signal must contain real-valued samples, not complex values.")
    x = np.asarray(raw, dtype=float).reshape(-1)
    if not np.all(np.isfinite(x)):
        raise ValueError("Signal contains missing or non-finite values.")
    if not isinstance(window_size, (int, np.integer)) or window_size < 32:
        raise ValueError("Window size must be an integer of at least 32 samples.")
    if not np.isfinite(overlap) or not 0 <= overlap < 1:
        raise ValueError("Overlap must be finite and in the range [0, 1).")
    if x.size < window_size:
        raise ValueError(f"Recording has {x.size} samples, fewer than the selected window size ({window_size}).")
    step = max(1, int(round(window_size * (1 - overlap))))
    starts = range(0, x.size - window_size + 1, step)
    return [x[start : start + window_size].copy() for start in starts]
