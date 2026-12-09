from __future__ import annotations

import numpy as np
from scipy import signal as scipy_signal
from scipy.stats import kurtosis, skew

_EPS = np.finfo(float).eps

FEATURE_GLOSSARY = {
    "mean": "Average signal amplitude. It can reveal an offset, but is not a fault indicator by itself.",
    "standard_deviation": "Spread of amplitudes around the mean; larger vibration variability can accompany abnormal operation.",
    "variance": "Squared standard deviation, expressed in amplitude squared.",
    "rms": "Root-mean-square amplitude; a measure of overall vibration level.",
    "peak_value": "Largest absolute sample in the window.",
    "peak_to_peak": "Difference between maximum and minimum samples.",
    "skewness": "Asymmetry of the amplitude distribution.",
    "kurtosis_pearson": "Pearson kurtosis (normal distribution is approximately 3); sensitive to impulsive samples.",
    "crest_factor": "Peak divided by RMS; relates the largest excursion to the overall level.",
    "shape_factor": "RMS divided by mean absolute amplitude.",
    "impulse_factor": "Peak divided by mean absolute amplitude.",
    "dominant_frequency_hz": "Frequency bin with the greatest non-DC window-corrected spectral power.",
    "spectral_centroid_hz": "Power-weighted mean frequency, describing where spectral power is concentrated.",
    "spectral_bandwidth_hz": "Power-weighted standard deviation of frequencies around the spectral centroid.",
    "spectral_energy": "Sum of one-sided Hann-window-normalized power bins. It approximates mean-square amplitude (input-amplitude squared), not energy in joules.",
    "frequency_rms_hz": "Square root of the power-weighted mean squared frequency, in Hz.",
    "band_energy_00_10_nyquist": "Power summed from 0% to 10% of Nyquist frequency; expressed in amplitude squared.",
    "band_energy_10_25_nyquist": "Power summed from 10% to 25% of Nyquist frequency; expressed in amplitude squared.",
    "band_energy_25_50_nyquist": "Power summed from 25% to 50% of Nyquist frequency; expressed in amplitude squared.",
    "band_energy_50_75_nyquist": "Power summed from 50% to 75% of Nyquist frequency; expressed in amplitude squared.",
    "band_energy_75_100_nyquist": "Power summed from 75% to 100% of Nyquist frequency, including the Nyquist bin; expressed in amplitude squared.",
}


def _validated_signal(signal: np.ndarray, sampling_rate: float, minimum_samples: int = 8) -> tuple[np.ndarray, float]:
    raw = np.asarray(signal)
    if np.iscomplexobj(raw):
        raise ValueError("Signal must contain real-valued samples, not complex values.")
    x = np.asarray(raw, dtype=float).reshape(-1)
    try:
        fs = float(sampling_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError("Sampling frequency must be a positive finite number in Hz.") from exc
    if x.size < minimum_samples:
        raise ValueError(f"At least {minimum_samples} samples are required.")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling frequency must be a positive finite number in Hz.")
    if not np.all(np.isfinite(x)):
        raise ValueError("Signal contains missing or non-finite values.")
    return x, fs


def _one_sided_spectral_power(x: np.ndarray, sampling_rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Return one-sided, Hann-window-normalized power per bin (amplitude squared)."""
    centred = x - np.mean(x)
    window = np.hanning(centred.size)
    window_energy = float(np.sum(window**2))
    if window_energy <= _EPS:
        return np.fft.rfftfreq(centred.size, d=1.0 / sampling_rate), np.zeros(centred.size // 2 + 1)
    transform = np.fft.rfft(centred * window)
    power = np.abs(transform) ** 2 / (centred.size * window_energy)
    # Fold negative-frequency energy into the positive-frequency bins. DC and
    # Nyquist (for even N) have no negative-frequency partner.
    if centred.size % 2 == 0:
        if power.size > 2:
            power[1:-1] *= 2.0
    elif power.size > 1:
        power[1:] *= 2.0
    frequencies = np.fft.rfftfreq(centred.size, d=1.0 / sampling_rate)
    return frequencies, power


def extract_features(window: np.ndarray, sampling_rate: float) -> dict[str, float]:
    """Compute documented time and frequency features for one finite signal window.

    Spectral energy is the sum of the one-sided Hann-window-normalized power
    spectrum. It approximates a window-weighted mean-square amplitude (units
    amplitude^2); it is not physical energy in joules.
    """
    x, fs = _validated_signal(window, sampling_rate, minimum_samples=8)
    abs_x = np.abs(x)
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=0))
    rms = float(np.sqrt(np.mean(np.square(x))))
    peak = float(np.max(abs_x))
    mean_abs = float(np.mean(abs_x))
    peak_to_peak = float(np.ptp(x))

    tolerance = _EPS * max(1.0, peak) * 16
    if std > tolerance:
        skew_value = float(skew(x, bias=False))
        kurt_value = float(kurtosis(x, fisher=False, bias=False))
        skew_value = skew_value if np.isfinite(skew_value) else 0.0
        kurt_value = kurt_value if np.isfinite(kurt_value) else 0.0
    else:
        skew_value = 0.0
        kurt_value = 0.0

    freqs, power = _one_sided_spectral_power(x, fs)
    power_sum = float(np.sum(power))
    if power_sum <= tolerance**2:
        dominant_frequency = centroid = bandwidth = frequency_rms = 0.0
    else:
        non_dc_power = power.copy()
        if non_dc_power.size:
            non_dc_power[0] = 0.0
        if float(non_dc_power.sum()) <= tolerance**2:
            dominant_frequency = 0.0
        else:
            dominant_frequency = float(freqs[int(np.argmax(non_dc_power))])
        centroid = float(np.sum(freqs * power) / power_sum)
        bandwidth = float(np.sqrt(np.sum((freqs - centroid) ** 2 * power) / power_sum))
        frequency_rms = float(np.sqrt(np.sum(freqs**2 * power) / power_sum))

    nyquist = fs / 2.0
    band_edges = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
    band_energy: dict[str, float] = {}
    for low_fraction, high_fraction in zip(band_edges[:-1], band_edges[1:]):
        low_hz, high_hz = low_fraction * nyquist, high_fraction * nyquist
        in_band = (freqs >= low_hz) & (freqs < high_hz if high_fraction < 1.0 else freqs <= high_hz)
        band_energy[
            f"band_energy_{int(low_fraction * 100):02d}_{int(high_fraction * 100):02d}_nyquist"
        ] = float(np.sum(power[in_band]))

    result = {
        "mean": mean,
        "standard_deviation": std,
        "variance": float(std**2),
        "rms": rms,
        "peak_value": peak,
        "peak_to_peak": peak_to_peak,
        "skewness": skew_value,
        "kurtosis_pearson": kurt_value,
        "crest_factor": peak / rms if rms > tolerance else 0.0,
        "shape_factor": rms / mean_abs if mean_abs > tolerance else 0.0,
        "impulse_factor": peak / mean_abs if mean_abs > tolerance else 0.0,
        "dominant_frequency_hz": dominant_frequency,
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": bandwidth,
        "spectral_energy": power_sum,
        "frequency_rms_hz": frequency_rms,
        **band_energy,
    }
    if not all(np.isfinite(value) for value in result.values()):
        raise ValueError("Signal magnitude is outside the supported numeric range for stable feature extraction.")
    return {key: float(value) for key, value in result.items()}


def fft_spectrum(signal: np.ndarray, sampling_rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Return a coherent-gain-corrected single-sided amplitude spectrum.

    Interior positive-frequency bins are doubled; DC and the Nyquist bin are
    not. The spectrum is mean-removed and Hann-windowed to reduce leakage.
    """
    x, fs = _validated_signal(signal, sampling_rate, minimum_samples=3)
    centred = x - np.mean(x)
    window = np.hanning(centred.size)
    gain = float(np.sum(window))
    frequencies = np.fft.rfftfreq(centred.size, d=1.0 / fs)
    if gain <= _EPS:
        return frequencies, np.zeros_like(frequencies)
    amplitude = np.abs(np.fft.rfft(centred * window)) / gain
    if centred.size % 2 == 0:
        if amplitude.size > 2:
            amplitude[1:-1] *= 2.0
    elif amplitude.size > 1:
        amplitude[1:] *= 2.0
    return frequencies, amplitude


def welch_psd(signal: np.ndarray, sampling_rate: float) -> tuple[np.ndarray, np.ndarray]:
    x, fs = _validated_signal(signal, sampling_rate, minimum_samples=8)
    return scipy_signal.welch(x, fs=fs, nperseg=min(1024, x.size), scaling="density")


def signal_summary(signal: np.ndarray, sampling_rate: float) -> dict[str, float]:
    x, fs = _validated_signal(signal, sampling_rate, minimum_samples=1)
    return {
        "samples": int(x.size),
        "duration_s": float(x.size / fs),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "rms": float(np.sqrt(np.mean(x**2))),
        "peak_to_peak": float(np.ptp(x)),
        "minimum": float(np.min(x)),
        "maximum": float(np.max(x)),
    }
