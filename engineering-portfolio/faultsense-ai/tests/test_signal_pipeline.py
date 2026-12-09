import numpy as np
import pytest

from src.preprocessing import preprocess_signal, segment_signal
from src.signal_features import extract_features, fft_spectrum, welch_psd


def test_preprocessing_removes_mean_and_normalizes():
    raw = np.array([1.0, 2.0, 3.0, 4.0] * 20)
    out = preprocess_signal(raw, detrend=True, normalize=True)
    assert abs(float(np.mean(out))) < 1e-12
    assert float(np.std(out)) == pytest.approx(1.0)


def test_constant_signal_normalization_is_rejected():
    with pytest.raises(ValueError, match="constant"):
        preprocess_signal(np.ones(100), normalize=True)


def test_segmentation_overlap_and_validation():
    x = np.arange(1000, dtype=float)
    windows = segment_signal(x, window_size=200, overlap=0.5)
    assert len(windows) == 9
    assert np.array_equal(windows[0][100:], windows[1][:100])
    with pytest.raises(ValueError):
        segment_signal(x, window_size=200, overlap=1.0)


def test_features_are_finite_for_zero_signal():
    features = extract_features(np.zeros(512), 12000)
    assert all(np.isfinite(value) for value in features.values())
    assert features["rms"] == 0.0
    assert features["crest_factor"] == 0.0


def test_fft_and_welch_peak_near_tone():
    fs = 4000.0
    t = np.arange(4096) / fs
    x = np.sin(2 * np.pi * 250 * t)
    freq, amplitude = fft_spectrum(x, fs)
    assert freq[int(np.argmax(amplitude))] == pytest.approx(250, abs=1)
    psd_freq, psd = welch_psd(x, fs)
    assert psd_freq[int(np.argmax(psd))] == pytest.approx(250, abs=5)


def test_fft_amplitude_scaling_and_spectral_energy_for_known_tone():
    fs = 4096.0
    n = 4096
    amplitude = 2.5
    frequency_hz = 256.0
    t = np.arange(n) / fs
    signal = amplitude * np.sin(2 * np.pi * frequency_hz * t)
    frequencies, spectrum = fft_spectrum(signal, fs)
    peak_index = int(np.argmax(spectrum))
    assert frequencies[peak_index] == pytest.approx(frequency_hz, abs=1e-9)
    assert spectrum[peak_index] == pytest.approx(amplitude, rel=1e-6)
    features = extract_features(signal, fs)
    assert features["spectral_energy"] == pytest.approx(np.mean(signal**2), rel=1e-6)
    band_names = [name for name in features if name.startswith("band_energy_")]
    assert sum(features[name] for name in band_names) == pytest.approx(features["spectral_energy"], rel=1e-10)


def test_near_constant_signal_features_remain_finite():
    signal = np.full(512, 1e-16) + np.linspace(-1e-20, 1e-20, 512)
    features = extract_features(signal, 12000)
    assert all(np.isfinite(value) for value in features.values())
    assert features["crest_factor"] == 0.0


def test_feature_and_fft_sampling_rate_validation():
    with pytest.raises(ValueError, match="positive finite"):
        extract_features(np.ones(128), float("nan"))
    with pytest.raises(ValueError, match="positive finite"):
        fft_spectrum(np.ones(128), 0)


def test_complex_signals_are_rejected_by_preprocessing_and_feature_extraction():
    complex_signal = np.ones(128, dtype=complex) * (1 + 1j)
    with pytest.raises(ValueError, match="real-valued"):
        preprocess_signal(complex_signal)
    with pytest.raises(ValueError, match="real-valued"):
        extract_features(complex_signal, 12000)
