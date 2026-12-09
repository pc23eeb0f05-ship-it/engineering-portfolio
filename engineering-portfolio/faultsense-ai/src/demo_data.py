from __future__ import annotations

import numpy as np

from .data_loader import FAULT_CLASSES, Recording


def make_synthetic_demo_recordings(
    recordings_per_class: int = 5,
    sampling_rate: float = 12000.0,
    duration_seconds: float = 2.5,
    seed: int = 17,
) -> list[Recording]:
    """Generate deterministic, explicitly synthetic signals for interface/testing demos."""
    if recordings_per_class < 2:
        raise ValueError("At least two independent synthetic recordings per class are required for grouped evaluation.")
    if duration_seconds <= 0 or sampling_rate <= 0:
        raise ValueError("Sampling rate and duration must be positive.")
    rng = np.random.default_rng(seed)
    sample_count = int(sampling_rate * duration_seconds)
    t = np.arange(sample_count, dtype=float) / sampling_rate
    records: list[Recording] = []
    for label_index, label in enumerate(FAULT_CLASSES):
        for rec_index in range(recordings_per_class):
            phase = rng.uniform(0, 2 * np.pi)
            base = 0.12 * np.sin(2 * np.pi * (45 + rec_index) * t + phase)
            noise = rng.normal(0, 0.07, sample_count)
            if label == "Healthy":
                signal = base + noise
            else:
                repetition_hz = (72, 96, 126)[label_index - 1] + rng.normal(0, 1.5)
                impulses = np.zeros(sample_count)
                impulse_indices = np.arange(0, sample_count, max(1, int(sampling_rate / repetition_hz)))
                impulses[impulse_indices] = rng.uniform(0.8, 1.2, len(impulse_indices))
                resonance = np.exp(-np.arange(min(160, sample_count)) / 28.0) * np.sin(
                    2 * np.pi * (1800 + 180 * label_index) * np.arange(min(160, sample_count)) / sampling_rate
                )
                pulse_train = np.convolve(impulses, resonance, mode="full")[:sample_count]
                amplitude = (0.7, 0.85, 1.0)[label_index - 1]
                signal = base + amplitude * pulse_train + noise
            records.append(Recording(
                recording_id=f"synthetic_{label_index}_{rec_index}",
                signal=signal,
                sampling_rate=sampling_rate,
                label=label,
                source_name=f"SYNTHETIC ONLY — {label} — recording {rec_index + 1}",
                metadata={
                    "provenance": "synthetic_demo",
                    "provenance_note": "Generated artificial vibration signal; not measured CWRU or factory data",
                    "motor_rpm": 1797,
                },
            ))
    return records
