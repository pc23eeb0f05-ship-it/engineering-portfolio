from __future__ import annotations

import pandas as pd

from .data_loader import Recording, validate_recordings
from .preprocessing import preprocess_signal, segment_signal
from .signal_features import extract_features


FEATURE_SCHEMA_VERSION = 2


def build_feature_table(
    recordings: list[Recording],
    window_size: int = 2048,
    overlap: float = 0.5,
    detrend: bool = True,
    normalize: bool = False,
) -> pd.DataFrame:
    validate_recordings(recordings)
    rows: list[dict[str, object]] = []
    for record in recordings:
        processed = preprocess_signal(record.signal, detrend=detrend, normalize=normalize)
        windows = segment_signal(processed, window_size=window_size, overlap=overlap)
        for index, window in enumerate(windows):
            row: dict[str, object] = extract_features(window, record.sampling_rate)
            row.update({
                "label": record.label,
                "recording_id": record.recording_id,
                "window_index": index,
                "source_name": record.source_name,
                "sampling_rate_hz": record.sampling_rate,
                "motor_rpm": record.metadata.get("motor_rpm"),
                "sensor": record.sensor,
                "provenance": record.metadata.get("provenance", "unknown"),
                "source_identifier": record.metadata.get("source_identifier", record.source_name),
            })
            rows.append(row)
    if not rows:
        raise ValueError("No signal windows were produced. Check recording lengths and window size.")
    return pd.DataFrame(rows)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {
        "label", "recording_id", "window_index", "source_name", "sampling_rate_hz",
        "motor_rpm", "sensor", "provenance", "source_identifier",
    }
    return [column for column in frame.select_dtypes(include="number").columns if column not in excluded]
